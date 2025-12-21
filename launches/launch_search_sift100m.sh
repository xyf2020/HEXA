log_file="/home/xuyifei/projects/bi_index/log/search_sift100m_$(date +%Y%m%d%H%M%S).log"
exec > >(tee "$log_file") 2>&1

echo "launch /home/xuyifei/projects/bi_index/cmake-build-release/src/search, parameter name: search_sift100m"
echo "parameters: --config /home/xuyifei/projects/bi_index/inis/sift100m.ini"
sync
sudo /bin/sh -c 'echo 3 > /proc/sys/vm/drop_caches'
echo "drop cache done!"
exec /home/xuyifei/projects/bi_index/cmake-build-release/src/search --config /home/xuyifei/projects/bi_index/inis/sift100m.ini
