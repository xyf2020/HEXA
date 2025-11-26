log_file="/home/xuyifei/projects/bi_index/log/build_index_sift100m_$(date +%Y%m%d%H%M%S).log"
exec > >(tee "$log_file") 2>&1

echo "launch /home/xuyifei/projects/bi_index/cmake-build-debug/src/build_index, parameter name: build_index_sift100m"
echo "parameters: --config /home/xuyifei/projects/bi_index/inis/sift100m.ini --clear_middle_result false --reuse true"
sync
sudo /bin/sh -c 'echo 3 > /proc/sys/vm/drop_caches'
echo "drop cache done!"
exec /home/xuyifei/projects/bi_index/cmake-build-debug/src/build_index --config /home/xuyifei/projects/bi_index/inis/sift100m.ini --clear_middle_result false --reuse true
