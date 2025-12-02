#!/bin/bash

# 检查参数数量
if [ $# -ne 2 ]; then
    echo "用法: $0 <二进制文件1> <二进制文件2>"
    exit 1
fi

FILE1="$1"
FILE2="$2"

# 检查文件是否存在且可读
check_file() {
    if [ ! -f "$1" ]; then
        echo "错误: 文件 '$1' 不存在！"
        exit 1
    fi
    if [ ! -r "$1" ]; then
        echo "错误: 文件 '$1' 不可读！"
        exit 1
    fi
}

check_file "$FILE1"
check_file "$FILE2"

# 创建临时文件（自动清理）
TMP1=$(mktemp)
TMP2=$(mktemp)
trap 'rm -f "$TMP1" "$TMP2"' EXIT

# 提取前100字节
echo "正在提取文件前100字节..."
dd if="$FILE1" of="$TMP1" bs=1 count=100 2>/dev/null
dd if="$FILE2" of="$TMP2" bs=1 count=100 2>/dev/null

# 检查文件实际大小是否不足100字节
SIZE1=$(stat -c %s "$FILE1")
SIZE2=$(stat -c %s "$FILE2")
if [ "$SIZE1" -lt 100 ]; then
    echo "警告: '$FILE1' 实际大小为 $SIZE1 字节（不足100字节）"
fi
if [ "$SIZE2" -lt 100 ]; then
    echo "警告: '$FILE2' 实际大小为 $SIZE2 字节（不足100字节）"
fi

# 比较差异并格式化输出
echo -e "\n=== 前100字节差异对比（十六进制+ASCII）==="
cmp -l "$TMP1" "$TMP2" | awk '
    BEGIN {
        printf "%-8s %-8s %-8s %-8s %-8s\n", "位置(十进制)", "位置(十六进制)", "文件1字节", "文件2字节", "ASCII字符"
        printf "%-8s %-8s %-8s %-8s %-8s\n", "----------", "----------", "--------", "--------", "--------"
    }
    {
        pos_dec = $1
        pos_hex = sprintf("%x", pos_dec)
        byte1 = sprintf("%02x", $2)
        byte2 = sprintf("%02x", $3)
        ascii1 = ($2 >= 32 && $2 <= 126) ? sprintf("%c", $2) : "."
        ascii2 = ($3 >= 32 && $3 <= 126) ? sprintf("%c", $3) : "."
        printf "%-8d 0x%-6s %-8s %-8s %-4s | %-4s\n", pos_dec, pos_hex, byte1, byte2, ascii1, ascii2
    }
'

# 如果无差异的提示
if [ $? -eq 0 ]; then
    echo -e "\n✅ 两个文件的前100字节完全一致！"
fi