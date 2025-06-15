//
// Created by xuyifei on 25-6-2.
//
#include <queue>
#include <numa.h>
#include <iostream>
#include <omp.h>
#include <vector>
#include "common_utils.h"

void print_current_cpu_affinity() {
    struct bitmask *cpumask = numa_get_run_node_mask();
    std::cout << "Current allowed CPUs: ";
    for (unsigned int cpu = 0; cpu < cpumask->size; cpu++) {
        if (numa_bitmask_isbitset(cpumask, cpu)) {
            std::cout << cpu << " ";
        }
    }
    std::cout << std::endl;
}

void print_node_cpus(int node) {
    struct bitmask *cpumask = numa_allocate_cpumask();
    if (numa_node_to_cpus(node, cpumask) != 0) {
        std::cerr << "Failed to get CPUs for node " << node << std::endl;
        return;
    }

    std::cout << "Node " << node << " CPUs: ";
    for (unsigned int cpu = 0; cpu < cpumask->size; cpu++) {
        if (numa_bitmask_isbitset(cpumask, cpu)) {
            std::cout << cpu << " ";
        }
    }
    std::cout << std::endl;
    numa_free_cpumask(cpumask);
}



int main() {
    std::cout << numa_available() << std::endl;
    int max_node = numa_max_node();          // 最大 NUMA 节点号
    int num_nodes = numa_num_configured_nodes();  // 配置的 NUMA 节点数
    int num_cpus = numa_num_configured_cpus();    // 配置的 CPU 总数

    std::cout << "NUMA nodes: " << num_nodes << " (max node: " << max_node << ")" << std::endl;
    std::cout << "Total CPUs: " << num_cpus << std::endl;
    print_current_cpu_affinity();
    for (int node = 0; node <= max_node; node++) {
        print_node_cpus(node);
    }

    std::priority_queue<int,std::vector<int>,std::greater<int>> q;
    PRIORITY_QUEUE_MAINTAIN_TOP_K(q,1,2);
    PRIORITY_QUEUE_MAINTAIN_TOP_K(q,2,2);
    PRIORITY_QUEUE_MAINTAIN_TOP_K(q,3,2);

    PRIORITY_QUEUE_TRAVERSE_AND_DELETE(q,x,{
        std::cout<<x<<std::endl;
    });
    std::cout<<omp_get_max_threads()<<std::endl;



    return 0;
}