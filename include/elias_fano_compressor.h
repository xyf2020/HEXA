//
// Created by xuyifei on 25-6-20.
//

#ifndef BI_INDEX_ELIAS_FANO_COMPRESSOR_H
#define BI_INDEX_ELIAS_FANO_COMPRESSOR_H

#include <inttypes.h>
#include <cassert>
#include <vector>
#include <queue>
#include <stack>
#include <unordered_map>
#include "graph_searcher.h"
#include "common_utils.h"

using std::vector;
// n最大2^24，低8位用直接映射，高16位置的残差用霍夫曼编码。
// 这里用一点激进的假设，假设霍夫曼编码的字符的最大值小于2^15
struct HuffmanNode {
    uint16_t leaf: 1; //是否是叶子节点
    uint16_t value: 15; // 如果是叶子节点，那么value存储的是源码；如果是非叶子节点，存储的是右孩子（one）在数组中相对自己位置的偏移量除以2！！！
    // 这里除以2是因为在霍夫曼树中，如果以深度优先的顺序存储树节点，左孩子子树的大小一定为奇数，所以右孩子相对自身的偏移量为偶数。为了节约空间，就存储偏移量的一半
};
struct DirectMapHuffmanNode {
    HuffmanNode node;
    uint16_t pos; // 数组中的绝对位置
};
static_assert(sizeof(HuffmanNode) == sizeof(uint16_t));
static_assert(sizeof(DirectMapHuffmanNode) == sizeof(uint32_t));

class BitWriter {
public:
    BitWriter() = default;

//    BitWriter(const BitWriter &) = delete;

    // 从最低位开始
    template<typename T>
    void writeBits(T x, int nBits) {
        assert(nBits <= sizeof(x) * 8);
        while (nBits > 0) {
            if (pos % 8 == 0) {
                buffer.emplace_back(x & 1);
            } else {
                buffer.back() |= (x & 1) << (pos % 8);
            }
            x >>= 1;
            --nBits;
            ++pos;
        }
    }

    void reset() {
        buffer.clear();
        pos = 0;
    }

    [[nodiscard]] std::pair<uint32_t, const std::vector<uint8_t> &> get() const {
        return {pos, buffer};
    }

protected:
    std::vector<uint8_t> buffer;
    uint32_t pos = 0;
};

//class BitReader {
//public:
//    BitReader(const uint8_t *data) : data(data) {
//        reset();
//    }
//
//    inline void reset() {
//        int t = reinterpret_cast<uintptr_t >(data) % 8;
//        if (t) {
//            t = 8 - t;
//            buffer = 0;
//            memcpy(&buffer, data, t);
//            bufferBit = t * 8;
//            p = reinterpret_cast<const uint64_t *>(data + t);
//        } else {
//            p = reinterpret_cast<const uint64_t *>(data);
//            buffer = *(p++);
//            bufferBit = 64;
//        }
//    }
//
//    inline uint8_t nextBit() {
//        uint8_t ans = buffer & 1;
//        if ((--bufferBit)) {
//            buffer >>= 1;
//        } else {
//            buffer = *(p++);
//            bufferBit = 64;
//        }
//        return ans;
//    }
//
//    inline uint32_t nextBits(uint8_t nBits) {
//        assert(nBits);
//        assert(nBits <= 16);
//        if (bufferBit >= nBits) {
//            uint32_t ans = __builtin_ia32_bextr_u32(static_cast<uint32_t>(buffer), nBits << 8);
//            bufferBit -= nBits;
//            if (bufferBit) {
//                buffer >>= nBits;
//            } else {
//                buffer = *(p++);
//                bufferBit = 64;
//            }
//            return ans;
//        } else {
//            uint32_t ans = static_cast<uint32_t>(buffer);
//            buffer = *(p++);
//            nBits -= bufferBit;
////            ans |= ((buffer & ((1 << nBits) - 1)) << bufferBit);
//            ans |= (__builtin_ia32_bextr_u32(static_cast<uint32_t>(buffer), nBits << 8) << bufferBit);
//            buffer >>= nBits;
//            bufferBit = 64 - nBits;
//            return ans;
//        }
//    }
//
//protected:
//    uint64_t buffer; // 沿着低地址侧存储
//    uint8_t bufferBit; // buffer内的有效bit数目
//    const uint64_t *p; // buffer之外的下一个int
//    const uint8_t *data;
//};

class BitReader {
    using buffer_t = uint32_t;
    static constexpr uint8_t bufferBit = sizeof(buffer_t) * 8;
public:
    BitReader(const uint8_t *data) {
        bi = reinterpret_cast<uintptr_t >(data) % sizeof(buffer_t);
        this->data = (buffer_t *) (data - bi);
        bi *= 8;
        buffer = data[0];
        by = 0;
    }

    inline uint8_t nextBit() {
        uint8_t ans = (buffer >> (bi++)) & 1;
        if (bi == bufferBit) {
            bi = 0;
            buffer = data[++by];
        }
        return ans;
    }

    inline uint32_t nextBits(uint8_t nBits) {
        assert(nBits <= 16);
        int mask = (1 << nBits) - 1;
        if (bi + nBits < bufferBit) {
            int ans = (buffer >> bi) & mask;
            bi += nBits;
            return ans;
        } else if (bi + nBits == bufferBit) {
            int ans = (buffer >> bi) & mask;
            bi = 0;
            buffer = data[++by];
            return ans;
        } else {
            uint32_t ans = buffer>>bi;
            buffer = data[++by];
            ans |= (buffer)<<bi;
            // todo
            return ans;
        }
    }

    inline void goback(int nBits) {
        if (nBits <= bi) {
            bi -= nBits;
        } else {
            by = by * 8 + bi - nBits;
            bi = by % 8;
            by = by / 8;
            buffer = data[by];
        }
    }

protected:
    buffer_t buffer;
    uint8_t bi = 0; // bit位置索引; 0到7
    int by = 0; // byte位
    const buffer_t *data;
};

/*
 * 编码后每一行的数据布局如下：
 * | 3byte | 也就是第一个int的低24位置，表示第一个邻居的id |
 * | 1byte | 也就是第一个int的高8位，邻居数目-1. 这里-1是很重要的，因为至少会有一个出度，并且-1之后就把可表示的最大邻居数目从255增加到了256. 将邻居数目记作m，这里存储m-1 |
 * | m-1 byte | 其他m-1个邻居的节点id的低8位编码 |
 * | 霍夫曼编码 | 其他m-1个邻居的节点的高16位置的残差的霍夫曼编码 |
 * */
class EliasFanoEncoder {
public:
    EliasFanoEncoder(int n, const uint32_t *csrOffsets, const int *csrValues) : n(n), alignedN(alignToPowerOfTwo(n)),
                                                                                compressedData(n) {
        assert(n <= (1 << 24));
        assert((alignedN >> 8) <= (1 << 16));
        std::cout << "start to count freq" << std::endl;
        vector<uint32_t> freq((alignedN >> 8), 0); // 统计高位残差的频率
        getFreq(n, csrOffsets, csrValues, freq);
        std::cout << "count freq done!" << std::endl;
        // 开始构建huffman tree
        std::priority_queue<BuildHuffmanNode *, std::vector<BuildHuffmanNode *>, BHNComp> pq;
        for (uint16_t i = 0; i < freq.size(); ++i) {
            if (freq[i]) {
                pq.push(new BuildHuffmanNode(i, freq[i]));
            }
        }
        while (pq.size() > 1) {
            auto px = pq.top();
            pq.pop();
            auto py = pq.top();
            pq.pop();
            pq.push(new BuildHuffmanNode(px, py));
        }
        auto root = pq.top();
        std::cout << "build huffman tree done" << std::endl;
        {
            // 检查构建好的树，确保最大深度不超过64
            int maxDepth = BuildHuffmanNode::getMaxDepth(root);
            std::cout << "max depth of buffman tree is: " << maxDepth << std::endl;
            assert(maxDepth <= 64);
        }
        // 下面对建好的树进行调整，目标是尽可能增加编码中0的数目
        {
            std::stack<BuildHuffmanNode *> s;
            s.emplace(root);
            while (!s.empty()) {
                auto node = s.top();
                s.pop();
                assert(node->one && node->zero || !node->zero && !node->one);
                if (node->zero) {// 非叶子节点
                    if (node->zero->freq < node->one->freq) {
                        std::swap(node->zero, node->one);
                    }
                    s.emplace(node->zero);
                    s.emplace(node->one);
                }
            }
        }
        // 下面开始记录每个字符对应的码字。
        std::unordered_map<uint16_t, std::pair<uint64_t, uint8_t>> codebook;
        buildCodebook(root, codebook);
        std::cout << "number of source codes: " << codebook.size() << std::endl;
        minCodeLen = std::accumulate(codebook.begin(), codebook.end(), std::numeric_limits<uint8_t>::max(),
                                     [](uint8_t a, const auto &b) { return std::min(a, b.second.second); });
        std::cout << "min code len: " << (int) minCodeLen << std::endl;
        std::cout << "average code len: " <<
                  (double) std::accumulate(codebook.begin(), codebook.end(), 0ll, [&freq](uint64_t a, const auto &b) {
                      return a + (size_t) b.second.second * freq[b.first];
                  }) / std::accumulate(freq.begin(), freq.end(), 0ll) << std::endl;
        // 下面编码
        BitWriter bw;
#pragma omp parallel for firstprivate(bw)
        for (int i = 0; i < n; ++i) {
            bw.reset();
            auto *nb = csrValues + csrOffsets[i];
            int nNb = csrOffsets[i + 1] - csrOffsets[i];
            auto &cps = compressedData[i];
            int _t = 0;
            for (int j = 1; j < nNb; ++j) {
                uint16_t hr = static_cast<uint16_t>(nb[j] >> 8) - static_cast<uint16_t>(nb[j - 1] >> 8);
                auto &code = codebook[hr];
                _t += code.second;
                bw.writeBits(code.first, static_cast<int>(code.second));
            }
            auto [nBit, codes] = bw.get();
            assert(nBit == _t);
            int nByte = NUM_ITER(nBit, 8);
            assert(cps.size() == 4 + nNb - 1);
            cps.insert(cps.end(), codes.data(), codes.data() + nByte);
            assert(cps.size() == 4 + nNb - 1 + nByte);
        }
        size_t totalSize = std::accumulate(compressedData.begin(), compressedData.end(), 0ll,
                                           [](size_t a, const auto &b) {
                                               return a + b.size();
                                           });
        assert(totalSize <= (size_t) (std::numeric_limits<uint32_t>::max()));
        /*
         * 下面开始想办法存储huffman tree，使之适合高效搜索
         * 方法就是把所有的huffmanNode先行存储，满足以下约束：
         *  1. root节点是数组中的第一个元素
         *  2. 对于非叶子节点，他的zero孩子在数组中的位置就是当前位置的下一个（深度优先顺序）
         *
         * */
        BuildHuffmanNode::makeTreeSize(root);
        huffmanTree.resize(root->treeSize);
        std::stack<std::pair<uint32_t, const BuildHuffmanNode *>> s;
        s.emplace(0, root);
        while (!s.empty()) {
            auto [pos, node] = s.top();
            s.pop();
            huffmanTree[pos] = HuffmanNode{
                    .leaf=(node->zero == nullptr),
                    .value=(node->zero == nullptr) ? node->value : static_cast<uint16_t>((node->zero->treeSize + 1)
                            >> 1)
            };
            if (node->zero) {
                s.emplace(pos + 1, node->zero);
                s.emplace(pos + 1 + node->zero->treeSize, node->one);
            }
        }
        // make direct mapping
        directMap.resize(1 << minCodeLen);
        for (int i = 0; i < directMap.size(); ++i) {
            int ptr = 0;
            for (int j = 0; j < minCodeLen; ++j) {
                auto &node = huffmanTree[ptr];
                if (i & (1 << j)) {
                    ptr += node.value * 2;
                } else {
                    ++ptr;
                }
            }
            directMap[i].pos = ptr;
            directMap[i].node = huffmanTree[ptr];
        }
        // 把vector整理成连续格式
        efOffsets.resize(n + 1);
        efValues.reserve(totalSize + 5);
        efValues.resize(totalSize);
        efOffsets[0] = 0;
        for (int i = 0; i < n; ++i) {
            efOffsets[i + 1] = efOffsets[i] + compressedData[i].size();
            memcpy(efValues.data() + efOffsets[i], compressedData[i].data(), compressedData[i].size());
        }
        efValues.emplace_back(0);
        efValues.emplace_back(0);
        efValues.emplace_back(0);
        efValues.emplace_back(0);
        assert(efOffsets[n] == totalSize);
        // 释放树
        BuildHuffmanNode::deleteAll(root);
        root = nullptr;
        std::cout << "encode done" << std::endl;
    }

    [[nodiscard]] const vector<HuffmanNode> &getHuffmanTree() const {
        return huffmanTree;
    }

    [[nodiscard]] std::pair<const uint32_t *, const uint8_t *> getEfCode() const {
        return {efOffsets.data(), efValues.data()};
    }

    [[nodiscard]] const vector<DirectMapHuffmanNode> &getDirectMap() const {
        return directMap;
    }

    uint8_t getMinCodeLen() const {
        return minCodeLen;
    }

protected:
    int n;
    int alignedN; // 对齐到2的幂
    uint8_t minCodeLen;
    vector<vector<uint8_t>> compressedData;
    vector<HuffmanNode> huffmanTree;
    vector<uint32_t> efOffsets;
    vector<uint8_t> efValues;
    vector<DirectMapHuffmanNode> directMap;

    struct BuildHuffmanNode {
        uint16_t value;
        uint32_t freq;
        uint32_t treeSize; // 以当前节点为根节点的字数的包含的节点个数，与freq是不同的。
        BuildHuffmanNode *zero = nullptr;
        BuildHuffmanNode *one = nullptr;

        BuildHuffmanNode(int _value, int _freq) : value(_value), freq(_freq) {}; // 叶子节点插入
        BuildHuffmanNode(BuildHuffmanNode *px, BuildHuffmanNode *py) : freq(px->freq + py->freq), zero(px), one(py) {
            assert(px);
            assert(py);
            if (px->freq < py->freq) {
                std::swap(zero, one);
            }
        }

        static int getMaxDepth(const BuildHuffmanNode *root) {
            return root ? recursionForMaxDepth(root) : 0;
        }

        static void makeTreeSize(BuildHuffmanNode *root) {
            if (root->zero) { // 非叶子节点
                makeTreeSize(root->zero);
                makeTreeSize(root->one);
                root->treeSize = root->zero->treeSize + root->one->treeSize + 1;
            } else {
                root->treeSize = 1;
            }
        }

        static void deleteAll(BuildHuffmanNode *root) {
            if (root->zero) {
                deleteAll(root->zero);
                deleteAll(root->one);
            }
            delete root;
        }

    private:
        static int recursionForMaxDepth(const BuildHuffmanNode *p) {
            if (p->zero) {
                return 1 + std::max(recursionForMaxDepth(p->zero), recursionForMaxDepth(p->one));
            } else {
                return 1;
            }
        }
    };

    // priority_queue 根据freq
    struct BHNComp {
        bool operator()(const BuildHuffmanNode *a, const BuildHuffmanNode *b) {
            return a->freq > b->freq;
        }
    };

    // result key源数据，范围小于2^15, value是pair，第一个为编码从最低位开始，第二个是编码长度
    void
    buildCodebook(const BuildHuffmanNode *root, std::unordered_map<uint16_t, std::pair<uint64_t, uint8_t>> &result) {
        recursionBuildCodebook(root, result, 0, 0);
    }

private:
    void recursionBuildCodebook(const BuildHuffmanNode *p,
                                std::unordered_map<uint16_t, std::pair<uint64_t, uint8_t>> &result, uint64_t code,
                                uint8_t nBit) {
        if (p->zero) { //非叶子节点
            recursionBuildCodebook(p->zero, result, code, nBit + 1);
            recursionBuildCodebook(p->one, result, code | (1LL << nBit), nBit + 1);
        } else {// 叶子节点
            assert(result.find(p->value) == result.end());
            result[p->value] = std::make_pair(code, nBit);
        }
    }

    void getFreq(int n, const uint32_t *csrOffsets, const int *csrValues, vector<uint32_t> &freq) {
        // todo 改成omp，但是要注意对freq的原子操作
        for (int i = 0; i < n; ++i) {
            auto *nb = csrValues + csrOffsets[i];
            int nNb = csrOffsets[i + 1] - csrOffsets[i];
            int headNb = nb[0];
            auto &cps = compressedData[i];
            cps.resize(4 + nNb - 1);
            memcpy(cps.data(), &headNb, 3); // 低3byte是第一个邻居的id
            cps[3] = nNb - 1; // 第4 byte是邻居数目-1
            for (int j = 1; j < nNb; ++j) {
                cps[3 + j] = static_cast<uint8_t>(nb[j] & ((1 << 8) - 1)); // 接下来装载除了第一个邻居以外其他邻居的id的低8bit
                auto highRsd = static_cast<uint16_t>(nb[j] >> 8) - static_cast<uint16_t>(nb[j - 1] >> 8);
                freq[highRsd]++;
            }
        }
    }
};

class EliasFanoDecoder : public NeighborGetter {
public:
    EliasFanoDecoder(int n, uint8_t minCodeLen, const vector<HuffmanNode> &huffmanTree, const uint32_t *efOffsets,
                     const uint8_t *efValues, const vector<DirectMapHuffmanNode> &directMap) : n(n),
                                                                                               huffmanTree(huffmanTree),
                                                                                               efOffsets(efOffsets),
                                                                                               efValues(efValues),
                                                                                               directMap(directMap),
                                                                                               minCodeLen(minCodeLen) {
        assert(minCodeLen > 0);
    }

    inline void getNeighbor(uint32_t x, vector<int> &nb) {
        _getNeighbor(x, nb);
    }

    inline void prefetch(uint32_t x) override {
        __builtin_prefetch(efValues + efOffsets[x], 0, 1);
    }

    inline void _getNeighbor(uint32_t x, vector<int> &nb) {
        assert(x < n);
        __builtin_prefetch(directMap.data(), 0, 1);
        __builtin_prefetch(huffmanTree.data(), 0, 1);
        auto *data = efValues + efOffsets[x];
        int nNb = data[3] + 1;
        nb.resize(nNb);
        memcpy(nb.data(), data, 3);
        int prevHigh = nb[0] >> 8;
        data += 3;
        for (int i = 1; i < nNb; ++i) {
            nb[i] = data[i];
        }
        BitReader bitReader(data + nNb);
        for (int i = 1; i < nNb; ++i) {
            const auto &dn = directMap[bitReader.nextBits(minCodeLen)];
            if (dn.node.leaf) {
                prevHigh += dn.node.value;
            } else {
                int ptr = dn.pos;
                if (bitReader.nextBit()) {
                    ptr += dn.node.value * 2;
                } else {
                    ++ptr;
                }
                while (true) {
                    auto &node = huffmanTree[ptr];
                    if (node.leaf) {
                        prevHigh += node.value;
                        break;
                    } else if (bitReader.nextBit()) {
                        ptr += node.value * 2;
                    } else {
                        ++ptr;
                    }
                }
            }
            nb[i] |= (prevHigh << 8);
        }
    }

    inline void _getNeighborWithoutDirect(uint32_t x, vector<int> &nb) {
        assert(x < n);
        nb.clear();
        auto *data = efValues + efOffsets[x];
        int nNb = data[3] + 1;
        nb.resize(nNb);
        memcpy(nb.data(), data, 3);
        int prevHigh = nb[0] >> 8;
        data += 3;
        for (int i = 1; i < nNb; ++i) {
            nb[i] = data[i];
        }
        BitReader bitReader(data + nNb);
        for (int i = 1; i < nNb; ++i) {
            int ptr = 0;
            while (true) {
                auto &node = huffmanTree[ptr];
                if (node.leaf) {
                    prevHigh += node.value;
                    break;
                } else if (bitReader.nextBit()) {
                    ptr += node.value * 2;
                } else {
                    ++ptr;
                }
            }
            nb[i] |= (prevHigh << 8);
        }
    }

protected:
    uint8_t minCodeLen;
    int n;
    const vector<HuffmanNode> &huffmanTree;
    const uint32_t *efOffsets;
    const uint8_t *efValues;
    const vector<DirectMapHuffmanNode> &directMap;
};

#endif //BI_INDEX_ELIAS_FANO_COMPRESSOR_H
