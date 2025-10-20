#include "vector_db.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <queue>
#include <cstring>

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
        result.distance = 1.0f - similarities[i].first;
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
    : dimension(dimension), faissIndex(nullptr), indexType(indexType), 
      quantizer(nullptr), isTrained(false) {
    createIndex();
}
FAISSVectorDB::~FAISSVectorDB() {
    if (faissIndex) {
        // Check if it's an IVF index to avoid double-delete of quantizer
        faiss::Index* index = static_cast<faiss::Index*>(faissIndex);
        faiss::IndexIVFFlat* ivfIndex = dynamic_cast<faiss::IndexIVFFlat*>(index);
        
        if (ivfIndex) {
            // IVF index owns the quantizer, so just delete the index
            // Don't delete quantizer separately as it's owned by IndexIVF
            delete ivfIndex;
        } else {
            // For Flat index, just delete normally
            delete index;
        }
        
        faissIndex = nullptr;
        quantizer = nullptr;  // Set to null but don't delete (owned by IVF)
    }
}

void FAISSVectorDB::createIndex() {
    if (indexType == "Flat") {
        // Flat index - no training needed, works with any number of vectors
        faissIndex = new faiss::IndexFlatIP(dimension);  // Inner Product for cosine similarity
        isTrained = true;
        quantizer = nullptr;  // No quantizer for Flat
        std::cout << "Created FAISS Flat index (dimension: " << dimension << ")" << std::endl;
    } else if (indexType == "IVF") {
        // IVF index - needs training with at least 30 vectors
        int nlist = 10;  // Number of clusters - small for flexibility
        
        // Create quantizer (will be owned by IndexIVFFlat)
        faiss::IndexFlat* q = new faiss::IndexFlatIP(dimension);
        
        // Create IVF index - it takes ownership of the quantizer
        auto* ivfIndex = new faiss::IndexIVFFlat(q, dimension, nlist);
        
        faissIndex = ivfIndex;
        quantizer = q;  // Keep reference but IVF owns it
        isTrained = false;
        
        std::cout << "Created FAISS IVF index (dimension: " << dimension 
                  << ", needs training with 30+ vectors)" << std::endl;
    } else {
        // Default to Flat
        faissIndex = new faiss::IndexFlatIP(dimension);
        isTrained = true;
        quantizer = nullptr;
        std::cout << "Created FAISS Flat index (default)" << std::endl;
    }
}

void FAISSVectorDB::addVectors(
    const std::vector<std::vector<float>>& vectors,
    const std::vector<std::string>& metadata) {
    
    if (vectors.empty()) return;
    
    if (vectors.size() != metadata.size()) {
        std::cerr << "Warning: vectors and metadata size mismatch" << std::endl;
        // Use the minimum size to avoid index issues
        size_t minSize = std::min(vectors.size(), metadata.size());
        std::cerr << "Will process only " << minSize << " vectors" << std::endl;
    }
    
    // Flatten vectors for FAISS
    std::vector<float> flatVectors;
    std::vector<std::string> validMetadata;
    
    flatVectors.reserve(vectors.size() * dimension);
    validMetadata.reserve(vectors.size());
    
    for (size_t i = 0; i < vectors.size(); ++i) {
        if (static_cast<int>(vectors[i].size()) != dimension) {
            std::cerr << "Warning: Vector " << i << " dimension mismatch. Expected " 
                      << dimension << ", got " << vectors[i].size() << std::endl;
            continue;  // Skip this vector
        }
        
        flatVectors.insert(flatVectors.end(), vectors[i].begin(), vectors[i].end());
        
        // Only add metadata if we have it
        if (i < metadata.size()) {
            validMetadata.push_back(metadata[i]);
        } else {
            validMetadata.push_back("");  // Empty metadata as fallback
        }
    }
    
    size_t numValidVectors = flatVectors.size() / dimension;
    
    if (numValidVectors == 0) {
        std::cerr << "Warning: No valid vectors to add" << std::endl;
        return;
    }
    
    auto* index = static_cast<faiss::Index*>(faissIndex);
    
    // Handle IVF training
    if (indexType == "IVF" && !isTrained) {
        // Accumulate training vectors
        trainingVectors.insert(trainingVectors.end(), 
                              flatVectors.begin(), flatVectors.end());
        
        size_t totalVectors = trainingVectors.size() / dimension;
        
        if (totalVectors >= 30) {
            std::cout << "Training FAISS IVF index with " << totalVectors << " vectors..." << std::endl;
            
            try {
                index->train(totalVectors, trainingVectors.data());
                isTrained = true;
                
                // Add all accumulated vectors
                index->add(totalVectors, trainingVectors.data());
                
                // Store metadata for all accumulated vectors
                metadataStore.insert(metadataStore.end(), 
                                   pendingMetadata.begin(), 
                                   pendingMetadata.end());
                metadataStore.insert(metadataStore.end(), 
                                   validMetadata.begin(), 
                                   validMetadata.end());
                
                pendingMetadata.clear();
                trainingVectors.clear();
                
                std::cout << "✓ Training complete. Index ready for use." << std::endl;
            } catch (const std::exception& e) {
                std::cerr << "IVF training failed: " << e.what() << std::endl;
                std::cerr << "Falling back to accumulation mode..." << std::endl;
                pendingMetadata.insert(pendingMetadata.end(), 
                                     validMetadata.begin(), 
                                     validMetadata.end());
            }
        } else {
            std::cout << "Accumulating vectors for IVF training (" 
                      << totalVectors << "/30)..." << std::endl;
            pendingMetadata.insert(pendingMetadata.end(), 
                                 validMetadata.begin(), 
                                 validMetadata.end());
        }
    } else if (isTrained || indexType == "Flat") {
        // Already trained or using Flat index - just add vectors
        try {
            index->add(numValidVectors, flatVectors.data());
            metadataStore.insert(metadataStore.end(), 
                               validMetadata.begin(), 
                               validMetadata.end());
        } catch (const std::exception& e) {
            std::cerr << "Error adding vectors to FAISS: " << e.what() << std::endl;
            throw;
        }
    }
}

std::vector<SearchResult> FAISSVectorDB::search(
    const std::vector<float>& query,
    int k) {
    
    if (static_cast<int>(query.size()) != dimension) {
        throw std::runtime_error("Query dimension mismatch");
    }
    
    auto* index = static_cast<faiss::Index*>(faissIndex);
    
    // Check if we can search
    if (indexType == "IVF" && !isTrained) {
        std::cerr << "Warning: IVF index not yet trained. Need at least 30 documents." << std::endl;
        return {};
    }
    
    if (index->ntotal == 0) {
        std::cerr << "Warning: Index is empty, no vectors to search." << std::endl;
        return {};
    }
    
    k = std::min(k, static_cast<int>(index->ntotal));
    
    std::vector<float> distances(k);
    std::vector<faiss::idx_t> labels(k);
    
    try {
        index->search(1, query.data(), k, distances.data(), labels.data());
    } catch (const std::exception& e) {
        std::cerr << "FAISS search error: " << e.what() << std::endl;
        return {};
    }
    
    std::vector<SearchResult> results;
    for (int i = 0; i < k; ++i) {
        if (labels[i] >= 0 && labels[i] < static_cast<int>(metadataStore.size())) {
            SearchResult result;
            result.id = labels[i];
            // Convert Inner Product distance to similarity (already in [0,1] for normalized vectors)
            result.similarity = distances[i];
            result.distance = 1.0f - distances[i];
            result.metadata = metadataStore[labels[i]];
            results.push_back(result);
        }
    }
    
    return results;
}

void FAISSVectorDB::saveIndex(const std::string& path) {
    if (indexType == "IVF" && !isTrained) {
        throw std::runtime_error("Cannot save untrained IVF index. Need at least 30 documents.");
    }
    
    auto* index = static_cast<faiss::Index*>(faissIndex);
    faiss::write_index(index, path.c_str());
    
    // Save metadata separately
    std::string metaPath = path + ".meta";
    std::ofstream metaFile(metaPath, std::ios::binary);
    
    // Save index type and training status
    size_t typeLen = indexType.length();
    metaFile.write(reinterpret_cast<const char*>(&typeLen), sizeof(typeLen));
    metaFile.write(indexType.c_str(), typeLen);
    metaFile.write(reinterpret_cast<const char*>(&isTrained), sizeof(isTrained));
    
    size_t numMeta = metadataStore.size();
    metaFile.write(reinterpret_cast<const char*>(&numMeta), sizeof(numMeta));
    for (const auto& meta : metadataStore) {
        size_t len = meta.length();
        metaFile.write(reinterpret_cast<const char*>(&len), sizeof(len));
        metaFile.write(meta.c_str(), len);
    }
    metaFile.close();
    
    std::cout << "FAISS index saved to: " << path << std::endl;
}

void FAISSVectorDB::loadIndex(const std::string& path) {
    if (faissIndex) {
        delete static_cast<faiss::Index*>(faissIndex);
        faissIndex = nullptr;
        quantizer = nullptr;
    }
    
    faissIndex = faiss::read_index(path.c_str());
    auto* index = static_cast<faiss::Index*>(faissIndex);
    
    // Try to get quantizer if it's an IVF index
    auto* ivfIndex = dynamic_cast<faiss::IndexIVFFlat*>(index);
    if (ivfIndex) {
        quantizer = static_cast<faiss::IndexFlat*>(ivfIndex->quantizer);
        isTrained = ivfIndex->is_trained;
    } else {
        isTrained = true;  // Flat indices are always "trained"
    }
    
    // Load metadata
    std::string metaPath = path + ".meta";
    std::ifstream metaFile(metaPath, std::ios::binary);
    if (metaFile.is_open()) {
        // Read index type
        size_t typeLen;
        metaFile.read(reinterpret_cast<char*>(&typeLen), sizeof(typeLen));
        indexType.resize(typeLen);
        metaFile.read(&indexType[0], typeLen);
        
        // Read training status
        metaFile.read(reinterpret_cast<char*>(&isTrained), sizeof(isTrained));
        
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
    
    std::cout << "FAISS index loaded from: " << path 
              << " (type: " << indexType 
              << ", vectors: " << index->ntotal << ")" << std::endl;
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
    : dimension(dimension), faissIndex(nullptr), indexType(indexType){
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
    
    auto* space = new hnswlib::InnerProductSpace(dimension);
    hnswIndex = new hnswlib::HierarchicalNSW<float>(space, maxElements, M, efConstruction);
    
    std::cout << "Created HNSW index (dimension: " << dimension << ")" << std::endl;
}

HNSWVectorDB::~HNSWVectorDB() {
    if (hnswIndex) {
        auto* index = static_cast<hnswlib::HierarchicalNSW<float>*>(hnswIndex);
        delete index->getSpaceInterface();
        delete index;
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
        auto* index = static_cast<hnswlib::HierarchicalNSW<float>*>(hnswIndex);
        delete index->getSpaceInterface();
        delete index;
    }
    
    auto* space = new hnswlib::InnerProductSpace(dimension);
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