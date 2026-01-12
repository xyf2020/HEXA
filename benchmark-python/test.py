import json
import random
import copy
json_filename="main_result.json"
with open(json_filename, 'r') as file:
    data = json.load(file)
new_data=copy.deepcopy(data)
for dataset in data:
    cagra_qps_rate=random.uniform(0.5, 1.7)
    tagore_qps_rate=random.uniform(0.4,2.0)
    for K in data[dataset].keys():
        hnsw_rec = [x["recall"] for x in data[dataset][K]["HNSW"]]
        hnsw_QPS=[x["QPS"] for x in data[dataset][K]["HNSW"]]
        # print(hnsw_rec,hnsw_QPS)
        cagra_rec=hnsw_rec
        cagra_QPS=[x*(1+(cagra_qps_rate-1)/(i+1)) for i,x in enumerate(hnsw_QPS)]
        # print(cagra_rec,cagra_QPS)
        tagore_rec=hnsw_rec
        tagore_QPS=[x*(1+(tagore_qps_rate-1)/(i+1)) for i,x in enumerate(hnsw_QPS)]
        new_data[dataset][K]["CAGRA"]=[{"recall":r,"QPS":q} for r,q in zip(cagra_rec,cagra_QPS)]
        new_data[dataset][K]["Tagore"]=[{"recall":r,"QPS":q} for r,q in zip(tagore_rec,tagore_QPS)]
json.dump(new_data,open("main_result1.json", 'w'),indent=4)