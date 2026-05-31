// ============================================================================
//  【模块精读 · 重定位 / 词袋数据库】 src/bow/database.cc
// ----------------------------------------------------------------------------
//  Database 是为重定位服务的 BoW(Bag-of-Words / 词袋) 检索引擎，基于 DBoW2，但
//  词典用的是 *SuperPoint 描述子*（FSuperpoint），而非传统 ORB —— 这样词袋也继承
//  了学习特征的抗光照能力。AirSLAM 实例化两个 Database：点描述子库 + junction 库。
//  关键方法：
//    · LoadVocabulary：从 .bin 反序列化词典；倒排表 _inverted_file 按词典大小开槽。
//    · FrameToBow：把一帧的 256 维描述子集合 transform 成 BoW 向量(可带 idf 权重)
//      与「单词→该帧哪些特征」的映射 word_features，并做归一化。
//    · AddFrame：建图时把关键帧写入倒排表 _inverted_file[word] 与 _frame_bow_vectors。
//    · Query：用查询帧 BoW 向量扫倒排表，统计每个候选帧与之共享的单词数。
//    · Score：两 BoW 向量的相似度（候选帧排序依据）。
//  数据库随地图一起 boost 序列化保存，重定位时随地图加载，实现「一次建图、多次复用」。
//  注：本精读版未含 voc/*.bin 词典文件，请按 README 从上游获取后放入 voc/。
// ============================================================================
#include "bow/database.h"
#include <climits>

Database::Database(){
}

Database::Database(SuperpointVocabularyPtr voc): _voc(voc){
  _inverted_file.resize(_voc->size());
}

Database::Database(const std::string voc_path){
  LoadVocabulary(voc_path);
}

void Database::LoadVocabulary(const std::string voc_path){
  SuperpointVocabulary voc_load;
  std::ifstream ifs(voc_path, std::ios::binary);
  boost::archive::binary_iarchive ia(ifs);
  ia >> voc_load;
  _voc = std::make_shared<SuperpointVocabulary>(voc_load);
  
  if(_inverted_file.empty()){
    _inverted_file.resize(_voc->size());
  }
}

void Database::LoadVocabulary(SuperpointVocabularyPtr voc){
  _voc = voc;
  if(_inverted_file.empty()){
    _inverted_file.resize(_voc->size());
  }
}

void Database::FrameToBow(FramePtr frame, DBoW2::WordIdToFeatures& word_features, DBoW2::BowVector& bow_vector){
  const Eigen::Matrix<float, 259, Eigen::Dynamic>& features_eigen = frame->GetAllFeatures();
  FrameToBow(features_eigen, word_features, bow_vector);
}

void Database::FrameToBow(const Eigen::Matrix<float, 259, Eigen::Dynamic>& features_eigen, 
    DBoW2::WordIdToFeatures& word_features, DBoW2::BowVector& bow_vector){
  int N = features_eigen.cols();
  std::vector<Eigen::Matrix<float, 256, 1>> features;
  features.reserve(N);
  for(int i = 0; i < N; i++){
    features.emplace_back(features_eigen.block(3, i, 256, 1));
  }
  _voc->transform(features, bow_vector, word_features);
}

void Database::FrameToBow(FramePtr frame, DBoW2::WordIdToFeatures& word_features, DBoW2::BowVector& bow_vector, 
    std::vector<DBoW2::WordId>& word_of_features){
  const Eigen::Matrix<float, 259, Eigen::Dynamic>& features_eigen = frame->GetAllFeatures();
  FrameToBow(features_eigen, word_features, bow_vector, word_of_features);
}


void Database::FrameToBow(const Eigen::Matrix<float, 259, Eigen::Dynamic>& features_eigen, 
    DBoW2::WordIdToFeatures& word_features, DBoW2::BowVector& bow_vector, std::vector<DBoW2::WordId>& word_of_features){
  int N = features_eigen.cols();
  if(N == 0) return; 

  // normalize 
  DBoW2::LNorm norm;
  bool must = _voc->m_scoring_object->mustNormalize(norm);
  for(int i = 0; i < N; i++){
    DBoW2::WordId id;
    DBoW2::WordValue w; // w is the idf value if TF_IDF, 1 if TF

    _voc->transform(features_eigen.block(3, i, 256, 1), id, w);
    if(w > 0){
      bow_vector.addWeight(id, w);
      word_features[id].emplace_back(i);
      word_of_features.push_back(id);
    }else{
      word_of_features.push_back(UINT_MAX);
    }
  }

  if(bow_vector.empty()) return;

  if(must){
    bow_vector.normalize(norm);
  }else{
    const double nd = bow_vector.size();
    for(DBoW2::BowVector::iterator vit = bow_vector.begin(); vit != bow_vector.end(); vit++){
      vit->second /= nd;
    }
  }
}

void Database::AddFrame(FramePtr frame){
  DBoW2::WordIdToFeatures word_features;
  DBoW2::BowVector bow_vector;
  FrameToBow(frame, word_features, bow_vector);
  AddFrame(frame, word_features, bow_vector);
}

void Database::AddFrame(FramePtr frame, const DBoW2::WordIdToFeatures& word_features, const DBoW2::BowVector& bow_vector){
  _frame_bow_vectors[frame] = bow_vector;

  // update inverted file
  for(auto& kv : word_features){
    const DBoW2::WordId& word_id = kv.first;
    _inverted_file[word_id][frame] = kv.second;
  }
}

void Database::Query(const DBoW2::BowVector& bow_vector, std::map<FramePtr, int>& frame_sharing_words){
  DBoW2::BowVector::const_iterator vit;
  for(vit = bow_vector.begin(); vit != bow_vector.end(); ++vit){
    const DBoW2::WordId word_id = vit->first;
    for(const auto& kv : _inverted_file[word_id]){
      FramePtr f = kv.first;
      if(frame_sharing_words.find(f) == frame_sharing_words.end()){
        frame_sharing_words[f] = 0;
      }
      frame_sharing_words[f]++;
    }
  }
}

double Database::Score(const DBoW2::BowVector& bow_vector1, const DBoW2::BowVector& bow_vector2){
  return _voc->score(bow_vector1, bow_vector2);
}