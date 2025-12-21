FILE1="/data1/xuyifei/ann_data/sift1b/GT.public.1B.ibin"
FILE2="/home/xuyifei/projects/bi_index/test_data/tmp_sift1b_gt.bin"

# 执行对比并提取核心信息
diff_detail=$(cmp -l "$FILE1" "$FILE2" 2>/dev/null)
if [ -z "$diff_detail" ]; then
    echo "两个文件完全相同，无不同字节"
else
    first_diff_byte=$(echo "$diff_detail" | head -n1 | awk '{print $1}')
    total_diff_bytes=$(echo "$diff_detail" | wc -l)
    echo "第一个不同的字节位置：第 $first_diff_byte 个字节"
    echo "总共有 $total_diff_bytes 个字节不同"
fi
