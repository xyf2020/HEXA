//
// Created by xuyifei on 25-5-9.
//

//#ifndef BI_INDEX_DEFINITION_LIST_H
//#define BI_INDEX_DEFINITION_LIST_H

#ifdef VECTOR_TYPE_FUNC // (name, type)
VECTOR_TYPE_FUNC("int8", int8_t)
VECTOR_TYPE_FUNC("uint8", uint8_t)
VECTOR_TYPE_FUNC("float",float)
#endif

#ifdef VECTOR_TYPE_RES_TYPE_FUNC // (name, vec_type, res_type)
VECTOR_TYPE_RES_TYPE_FUNC("float",float,float)
VECTOR_TYPE_RES_TYPE_FUNC("int8",int8_t,int)
VECTOR_TYPE_RES_TYPE_FUNC("uint8",uint8_t,int)
#endif

#ifdef VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC // (name, vec_type, res_type, _distType )
    VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC("float",float,float,DistanceType::l2)
    VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC("int8",int8_t,int,DistanceType::l2)
    VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC("uint8",uint8_t,int,DistanceType::l2)
    VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC("float",float,float,DistanceType::cosine)
    VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC("int8",int8_t,int,DistanceType::cosine)
    VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC("uint8",uint8_t,int,DistanceType::cosine)
#endif

//#endif //BI_INDEX_DEFINITION_LIST_H
