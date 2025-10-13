#include "vector_db.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <queue>

// For FAISS
#ifdef USE_FAISS
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/index_io.h>
#endif

// For Hnswlib
#ifdef USE_HNSWLIB
#include <hnswlib/hnswlib.h>
#endif

// ============== InMemoryVectorDB Implementation ==============

InMemoryVectorDB::InMemoryVectorDB(int dimension) : dimension(dimension) {}

void InMemoryVectorDB::addVectors(
    const std::vector<std::vector<float>>& newVectors,
    const std::vector<std::string>& metadata) {
    
    if (newVectors.size() != metadata.size()) {
        throw std::runtime_error("Vectors and metadata size mismatch");
    }
    
    for (size_t i = 0; i < newVectors.size(); ++i) {
        if (static_cast<int>(newVectors[i].size()) != dimension) {
            throw std::runtime_error("Vector dimension mismatch");
        }
        vectors.push_back(newVectors[i]);
        metadataStore.push_back(metadata[i]);
    }
}

float InMemoryVectorDB::cosineSimilarity(
    const std::vector<float>& a,
    const std::vector<float>& b) {
    
    if (a.size() != b.size() || a.empty()) {
        return 0.0f;
    }
    
    float dotProduct = 0.0f;
    float normA = 0.0f;
    float normB = 0.0f;
    
    for (size_t i = 0; i < a.size(); ++i) {
        dotProduct += a[i] * b[i];
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }
    
    normA = std::sqrt(normA);
    normB = std::sqrt(normB);
    
    if (normA == 0.0f || normB == 0.0f) {
        return 0.0f;
    }
    
    return dotProduct / (normA * normB);
}

std::vector<SearchResult> InMemoryVectorDB::search(
    const std::vector<float>& query,
    int k) {
    
    if (static_cast<int>(query.size()) != dimension) {
        throw std::runtime_error("Query dimension mismatch");
    }
    
    // Calculate similarities for all vectors
    std::vector<std::pair<float, size_t>> similarities;
    for (size_t i = 0; i < vectors.size(); ++i) {
        float sim = cosineSimilarity(query, vectors[i]);
        similarities.push_back({sim, i});
    }
    
    // Sort by similarity (descending)
    std::sort(similarities.begin(), similarities.end(),
              [](const auto& a, const auto& b) {
                  return a.first > b.first;
              });
    
    // Get top K results
    std::vector<SearchResult> results;
    int numResults = std::min(k, static_cast<int>(similarities.size()));
    
    for (int i = 0; i < numResults; ++i) {
        SearchResult result;
        result.id = similarities[i].second;
        result.similarity = similarities[i].first;
        result.distance = 1.0f - similarities[i].first;  // Convert to distance
        result.metadata = metadataStore[result.id];
        results.push_back(result);
    }
    
    return results;
}

void InMemoryVectorDB::saveIndex(const std::string& path) {
    std::ofstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file for writing: " + path);
    }
    
    // Write dimension and size
    file.write(reinterpret_cast<const char*>(&dimension), sizeof(dimension));
    size_t numVectors = vectors.size();
    file.write(reinterpret_cast<const char*>(&numVectors), sizeof(numVectors));
    
    // Write vectors
    for (const auto& vec : vectors) {
        file.write(reinterpret_cast<const char*>(vec.data()), 
                   vec.size() * sizeof(float));
    }
    
    // Write metadata
    for (const auto& meta : metadataStore) {
        size_t len = meta.length();
        file.write(reinterpret_cast<const char*>(&len), sizeof(len));
        file.write(meta.c_str(), len);
    }
    
    file.close();
    std::cout << "Index saved to: " << path << std::endl;
}

void InMemoryVectorDB::loadIndex(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file for reading: " + path);
    }
    
    // Read dimension and size
    int loadedDim;
    file.read(reinterpret_cast<char*>(&loadedDim), sizeof(loadedDim));
    if (loadedDim != dimension) {
        throw std::runtime_error("Dimension mismatch in loaded index");
    }
    
    size_t numVectors;
    file.read(reinterpret_cast<char*>(&numVectors), sizeof(numVectors));
    
    // Read vectors
    vectors.clear();
    vectors.reserve(numVectors);
    for (size_t i = 0; i < numVectors; ++i) {
        std::vector<float> vec(dimension);
        file.read(reinterpret_cast<char*>(vec.data()), 
                  dimension * sizeof(float));
        vectors.push_back(vec);
    }
    
    // Read metadata
    metadataStore.clear();
    metadataStore.reserve(numVectors);
    for (size_t i = 0; i < numVectors; ++i) {
        size_t len;
        file.read(reinterpret_cast<char*>(&len), sizeof(len));
        std::string meta(len, ' ');
        file.read(&meta[0], len);
        metadataStore.push_back(meta);
    }
    
    file.close();
    std::cout << "Index loaded from: " << path 
              << " (" << vectors.size() << " vectors)" << std::endl;
}

std::string InMemoryVectorDB::getMetadata(size_t id) const {
    if (id >= metadataStore.size()) {
        return "";
    }
    return metadataStore[id];
}

// ============== FAISS VectorDB Implementation ==============

#ifdef USE_FAISS

FAISSVectorDB::FAISSVectorDB(int dimension, const std::string& indexType)
    : dimension(dimension), faissIndex(nullptr), indexType(indexType) {
    createIndex();
}

FAISSVectorDB::~FAISSVectorDB() {
    if (faissIndex) {
        delete static_cast<faiss::Index*>(faissIndex);
    }
}

void FAISSVectorDB::createIndex() {
    if (indexType == "Flat") {
        faissIndex = new faiss::IndexFlatL2(dimension);
    } else if (indexType == "IVF") {
        // IVF with 100 centroids
        auto quantizer = new faiss::IndexFlatL2(dimension);
        faissIndex = new faiss::IndexIVFFlat(quantizer, dimension, 100);
    } else {
        faissIndex = new faiss::IndexFlatL2(dimension);
    }
}

void FAISSVectorDB::addVectors(
    const std::vector<std::vector<float>>& vectors,
    const std::vector<std::string>& metadata) {
    
    if (vectors.empty()) return;
    
    // Flatten vectors for FAISS
    std::vector<float> flatVectors;
    flatVectors.reserve(vectors.size() * dimension);
    
    for (const auto& vec : vectors) {
        if (static_cast<int>(vec.size()) != dimension) {
            throw std::runtime_error("Vector dimension mismatch");
        }
        flatVectors.insert(flatVectors.end(), vec.begin(), vec.end());
    }
    
    // Add to FAISS index
    auto* index = static_cast<faiss::Index*>(faissIndex);
    index->add(vectors.size(), flatVectors.data());
    
    // Store metadata
    metadataStore.insert(metadataStore.end(), metadata.begin(), metadata.end());
}

std::vector<SearchResult> FAISSVectorDB::search(
    const std::vector<float>& query,
    int k) {
    
    auto* index = static_cast<faiss::Index*>(faissIndex);
    
    std::vector<float> distances(k);
    std::vector<faiss::idx_t> labels(k);
    
    index->search(1, query.data(), k, distances.data(), labels.data());
    
    std::vector<SearchResult> results;
    for (int i = 0; i < k; ++i) {
        if (labels[i] >= 0) {
            SearchResult result;
            result.id = labels[i];
            result.distance = distances[i];
            result.similarity = 1.0f / (1.0f + distances[i]);
            result.metadata = getMetadata(labels[i]);
            results.push_back(result);
        }
    }
    
    return results;
}

void FAISSVectorDB::saveIndex(const std::string& path) {
    auto* index = static_cast<faiss::Index*>(faissIndex);
    faiss::write_index(index, path.c_str());
    
    // Save metadata separately
    std::string metaPath = path + ".meta";
    std::ofstream metaFile(metaPath, std::ios::binary);
    size_t numMeta = metadataStore.size();
    metaFile.write(reinterpret_cast<const char*>(&numMeta), sizeof(numMeta));
    for (const auto& meta : metadataStore) {
        size_t len = meta.length();
        metaFile.write(reinterpret_cast<const char*>(&len), sizeof(len));
        metaFile.write(meta.c_str(), len);
    }
    metaFile.close();
}

void FAISSVectorDB::loadIndex(const std::string& path) {
    if (faissIndex) {
        delete static_cast<faiss::Index*>(faissIndex);
    }
    
    faissIndex = faiss::read_index(path.c_str());
    
    // Load metadata
    std::string metaPath = path + ".meta";
    std::ifstream metaFile(metaPath, std::ios::binary);
    if (metaFile.is_open()) {
        size_t numMeta;
        metaFile.read(reinterpret_cast<char*>(&numMeta), sizeof(numMeta));
        metadataStore.clear();
        metadataStore.reserve(numMeta);
        for (size_t i = 0; i < numMeta; ++i) {
            size_t len;
            metaFile.read(reinterpret_cast<char*>(&len), sizeof(len));
            std::string meta(len, ' ');
            metaFile.read(&meta[0], len);
            metadataStore.push_back(meta);
        }
        metaFile.close();
    }
}

size_t FAISSVectorDB::size() const {
    auto* index = static_cast<faiss::Index*>(faissIndex);
    return index->ntotal;
}

std::string FAISSVectorDB::getMetadata(size_t id) const {
    if (id >= metadataStore.size()) {
        return "";
    }
    return metadataStore[id];
}

#else

// Stub implementation when FAISS is not available
FAISSVectorDB::FAISSVectorDB(int dimension, const std::string& indexType)
    : dimension(dimension), faissIndex(nullptr), indexType(indexType) {
    std::cerr << "FAISS not available. Compile with -DUSE_FAISS" << std::endl;
}

FAISSVectorDB::~FAISSVectorDB() {}

void FAISSVectorDB::createIndex() {}

void FAISSVectorDB::addVectors(
    const std::vector<std::vector<float>>&,
    const std::vector<std::string>&) {
    throw std::runtime_error("FAISS not available");
}

std::vector<SearchResult> FAISSVectorDB::search(const std::vector<float>&, int) {
    throw std::runtime_error("FAISS not available");
}

void FAISSVectorDB::saveIndex(const std::string&) {
    throw std::runtime_error("FAISS not available");
}

void FAISSVectorDB::loadIndex(const std::string&) {
    throw std::runtime_error("FAISS not available");
}

size_t FAISSVectorDB::size() const { return 0; }
std::string FAISSVectorDB::getMetadata(size_t) const { return ""; }

#endif

// ============== HNSW VectorDB Implementation ==============

#ifdef USE_HNSWLIB

HNSWVectorDB::HNSWVectorDB(int dimension, size_t maxElements, 
                           size_t M, size_t efConstruction)
    : dimension(dimension), hnswIndex(nullptr), maxElements(maxElements),
      M(M), efConstruction(efConstruction), currentSize(0) {
    
    auto* index = new hnswlib::L2Space(dimension);
    hnswIndex = new hnswlib::HierarchicalNSW<float>(index, maxElements, M, efConstruction);
}

HNSWVectorDB::~HNSWVectorDB() {
    if (hnswIndex) {
        delete static_cast<hnswlib::HierarchicalNSW<float>*>(hnswIndex);
    }
}

void HNSWVectorDB::addVectors(
    const std::vector<std::vector<float>>& vectors,
    const std::vector<std::string>& metadata) {
    
    auto* index = static_cast<hnswlib::HierarchicalNSW<float>*>(hnswIndex);
    
    for (size_t i = 0; i < vectors.size(); ++i) {
        if (currentSize >= maxElements) {
            throw std::runtime_error("Maximum elements reached");
        }
        index->addPoint(vectors[i].data(), currentSize);
        metadataStore.push_back(metadata[i]);
        currentSize++;
    }
}

std::vector<SearchResult> HNSWVectorDB::search(
    const std::vector<float>& query,
    int k) {
    
    auto* index = static_cast<hnswlib::HierarchicalNSW<float>*>(hnswIndex);
    
    auto result = index->searchKnn(query.data(), k);
    
    std::vector<SearchResult> results;
    while (!result.empty()) {
        auto pair = result.top();
        result.pop();
        
        SearchResult sr;
        sr.id = pair.second;
        sr.distance = pair.first;
        sr.similarity = 1.0f / (1.0f + pair.first);
        sr.metadata = getMetadata(pair.second);
        results.push_back(sr);
    }
    
    std::reverse(results.begin(), results.end());
    return results;
}

void HNSWVectorDB::setEf(size_t ef) {
    auto* index = static_cast<hnswlib::HierarchicalNSW<float>*>(hnswIndex);
    index->setEf(ef);
}

void HNSWVectorDB::saveIndex(const std::string& path) {
    auto* index = static_cast<hnswlib::HierarchicalNSW<float>*>(hnswIndex);
    index->saveIndex(path);
    
    // Save metadata
    std::string metaPath = path + ".meta";
    std::ofstream metaFile(metaPath, std::ios::binary);
    size_t numMeta = metadataStore.size();
    metaFile.write(reinterpret_cast<const char*>(&numMeta), sizeof(numMeta));
    for (const auto& meta : metadataStore) {
        size_t len = meta.length();
        metaFile.write(reinterpret_cast<const char*>(&len), sizeof(len));
        metaFile.write(meta.c_str(), len);
    }
    metaFile.close();
}

void HNSWVectorDB::loadIndex(const std::string& path) {
    if (hnswIndex) {
        delete static_cast<hnswlib::HierarchicalNSW<float>*>(hnswIndex);
    }
    
    auto* space = new hnswlib::L2Space(dimension);
    hnswIndex = new hnswlib::HierarchicalNSW<float>(space, path);
    
    auto* index = static_cast<hnswlib::HierarchicalNSW<float>*>(hnswIndex);
    currentSize = index->getCurrentElementCount();
    
    // Load metadata
    std::string metaPath = path + ".meta";
    std::ifstream metaFile(metaPath, std::ios::binary);
    if (metaFile.is_open()) {
        size_t numMeta;
        metaFile.read(reinterpret_cast<char*>(&numMeta), sizeof(numMeta));
        metadataStore.clear();
        metadataStore.reserve(numMeta);
        for (size_t i = 0; i < numMeta; ++i) {
            size_t len;
            metaFile.read(reinterpret_cast<char*>(&len), sizeof(len));
            std::string meta(len, ' ');
            metaFile.read(&meta[0], len);
            metadataStore.push_back(meta);
        }
        metaFile.close();
    }
}

size_t HNSWVectorDB::size() const {
    return currentSize;
}

std::string HNSWVectorDB::getMetadata(size_t id) const {
    if (id >= metadataStore.size()) {
        return "";
    }
    return metadataStore[id];
}

#else

// Stub implementation when Hnswlib is not available
HNSWVectorDB::HNSWVectorDB(int dimension, size_t, size_t, size_t)
    : dimension(dimension), hnswIndex(nullptr), currentSize(0) {
    std::cerr << "Hnswlib not available. Compile with -DUSE_HNSWLIB" << std::endl;
}

HNSWVectorDB::~HNSWVectorDB() {}

void HNSWVectorDB::addVectors(const std::vector<std::vector<float>>&,
                              const std::vector<std::string>&) {
    throw std::runtime_error("Hnswlib not available");
}

std::vector<SearchResult> HNSWVectorDB::search(const std::vector<float>&, int) {
    throw std::runtime_error("Hnswlib not available");
}

void HNSWVectorDB::setEf(size_t) {}
void HNSWVectorDB::saveIndex(const std::string&) {
    throw std::runtime_error("Hnswlib not available");
}

void HNSWVectorDB::loadIndex(const std::string&) {
    throw std::runtime_error("Hnswlib not available");
}

size_t HNSWVectorDB::size() const { return 0; }
std::string HNSWVectorDB::getMetadata(size_t) const { return ""; }

#endif

// ============== Annoy VectorDB (Stub) ==============

AnnoyVectorDB::AnnoyVectorDB(int dimension, int nTrees)
    : dimension(dimension), annoyIndex(nullptr), nTrees(nTrees), isBuilt(false) {
    std::cerr << "Annoy implementation placeholder" << std::endl;
}

AnnoyVectorDB::~AnnoyVectorDB() {}

void AnnoyVectorDB::addVectors(const std::vector<std::vector<float>>&,
                               const std::vector<std::string>&) {}

std::vector<SearchResult> AnnoyVectorDB::search(const std::vector<float>&, int) {
    return {};
}

void AnnoyVectorDB::build() {}
void AnnoyVectorDB::saveIndex(const std::string&) {}
void AnnoyVectorDB::loadIndex(const std::string&) {}
size_t AnnoyVectorDB::size() const { return 0; }
std::string AnnoyVectorDB::getMetadata(size_t) const { return ""; }

// ============== VectorDB Factory ==============

std::unique_ptr<VectorDatabase> VectorDBFactory::createDB(
    DBType type,
    int dimension,
    const std::string& config) {
    
    switch (type) {
        case DBType::FAISS_FLAT:
            return std::make_unique<FAISSVectorDB>(dimension, "Flat");
            
        case DBType::FAISS_IVF:
            return std::make_unique<FAISSVectorDB>(dimension, "IVF");
            
        case DBType::HNSW:
            return std::make_unique<HNSWVectorDB>(dimension);
            
        case DBType::IN_MEMORY:
            return std::make_unique<InMemoryVectorDB>(dimension);
            
        case DBType::ANNOY:
            return std::make_unique<AnnoyVectorDB>(dimension);
            
        default:
            return std::make_unique<InMemoryVectorDB>(dimension);
    }
}
