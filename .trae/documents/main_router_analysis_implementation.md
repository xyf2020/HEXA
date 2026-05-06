# main_router_analysis.cpp 实现计划

## 任务概述
根据注释完成 `/home/xuyifei/projects/bi_index/src/main_router_analysis.cpp`，实现一个命令行工具，用于调用 `final_ns::RouterAnalysis` 的 `analysis` 方法进行路由分析。

## 需求分析

根据注释要求：
1. 通过命令行输入：`datafilename`, `queryfilename`, `gtfilename`, `indexfilename`, `k`
2. 输入多组参数：`(efSearch, glook, reach_limit)`
3. 针对每一组参数，调用 `final_ns::RouterAnalysis::analysis`

## 参考实现
- `main_final_search.cpp` - 类似的命令行解析和模板实例化模式
- `RouterAnalysis` 类定义在 `final.h` 中
- `analysis` 方法签名：`void analysis(unsigned K, unsigned efSearch, unsigned gLook, unsigned reach_limit)`

## 实现步骤

### 1. 添加必要的头文件
- `boost/program_options.hpp` - 命令行参数解析
- `iostream`, `string`, `vector` - 标准库
- `final.h` - RouterAnalysis 类定义

### 2. 定义参数解析函数
- 解析三元组字符串 `(efSearch, glook, reach_limit)` 的函数

### 3. 实现模板函数 `do_analysis`
- 参数：dataFilename, indexFilename, queryFilename, gtFilename, K, 参数组列表
- 创建 `RouterAnalysis<vec_t, res_t, distanceType>` 对象
- 对每组参数调用 `analysis` 方法

### 4. 实现 main 函数
- 使用 `boost::program_options` 定义命令行选项：
  - `data` - 数据文件路径
  - `index` - 索引文件路径
  - `query` - 查询文件路径
  - `gt` - ground truth 文件路径
  - `k` - 搜索的 K 值
  - `vec-type` - 向量类型 (float, uint8, int8)
  - `dist-type` - 距离类型 (l2, cosine)
  - `triple` - 参数三元组 (efSearch,glook,reach_limit)，可多次指定
- 解析参数并调用对应的模板实例

### 5. 使用 definition_list.h 进行模板实例化
- 使用项目定义的宏 `VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC` 进行条件编译

## 代码结构

```cpp
#include <boost/program_options.hpp>
#include <iostream>
#include <string>
#include <vector>
#include "final.h"

namespace po = boost::program_options;
using std::string, std::vector;

// 解析三元组字符串
static bool parse_triple(const string &s, unsigned &efSearch, unsigned &glook, unsigned &reach_limit);

// 模板函数执行分析
template<typename vec_t, typename res_t, DistanceType distType>
static void do_analysis(const string &dataFilename,
                        const string &indexFilename,
                        const string &queryFilename,
                        const string &gtFilename,
                        unsigned K,
                        const vector<std::tuple<unsigned, unsigned, unsigned>> &triples);

int main(int argc, char *argv[]) {
    // 命令行参数解析和调用
}
```
