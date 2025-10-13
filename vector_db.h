#ifndef VECTOR_DB_H
#define VECTOR_DB_H

#include <vector>
#include <string>
#include <memory>
#include <stdexcept>
#include <iostream>

#ifdef USE_FAISS
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/index_io.h>
#endif

#ifdef USE_HNSWLIB
#include <hnswlib/hnswlib.h>
#endif

struct SearchResult {
    size_t id;
    float distance;
    float similarity;
    std::string metadata;
};

class VectorDatabase {
public:
    virtual ~VectorDatabase() = default;

    virtual void addVectors(const std::vector<std::vector<float>>& vectors, 
                            const std::vector<std::string>& metadata) = 0;

    virtual std::vector<SearchResult> search(const std::vector<float>& query, int k) = 0;

    virtual void saveIndex(const std::string& path) = 0;

    virtual void loadIndex(const std::string& path) = 0;

    virtual size_t size() const = 0;

    virtual std::string getMetadata(size_t id) const = 0;
};

class InMemoryVectorDB : public VectorDatabase {
private:
    int dimension;
    std::vector<std::vector<float>> vectors;
    std::vector<std::string> metadataStore;

    float cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b);

public:
    InMemoryVectorDB(int dimension);
    void addVectors(const std::vector<std::vector<float>>& vectors, 
                    const std::vector<std::string>& metadata) override;
    std::vector<SearchResult> search(const std::vector<float>& query, int k) override;
    void saveIndex(const std::string& path) override;
    void loadIndex(const std::string& path) override;
    size_t size() const override { return vectors.size(); }
    std::string getMetadata(size_t id) const override;
};

#ifdef USE_FAISS
class FAISSVectorDB : public VectorDatabase {
private:
    int dimension;   
    faiss::Index* faissIndex;
    std::string indexType;
    std::vector<std::string> metadataStore;

    void createIndex();

public:
    FAISSVectorDB(int dimension, const std::string& indexType = "Flat");
    ~FAISSVectorDB() override;

    void addVectors(const std::vector<std::vector<float>>& vectors, 
                    const std::vector<std::string>& metadata) override;
    std::vector<SearchResult> search(const std::vector<float>& query, int k) override;
    void saveIndex(const std::string& path) override;
    void loadIndex(const std::string& path) override;
    size_t size() const override;
    std::string getMetadata(size_t id) const override;
};
#else
class FAISSVectorDB : public VectorDatabase {
private:
    int dimension;
    void* faissIndex;
    std::string indexType;
    std::vector<std::string> metadataStore;

    void createIndex();

public:
    FAISSVectorDB(int dimension, const std::string& indexType = "Flat");
    ~FAISSVectorDB() override;
    void addVectors(const std::vector<std::vector<float>>&, const std::vector<std::string>&) override;
    std::vector<SearchResult> search(const std::vector<float>&, int) override;
    void saveIndex(const std::string&) override;
    void loadIndex(const std::string&) override;
    size_t size() const override;
    std::string getMetadata(size_t) const override;
};
#endif

#ifdef USE_HNSWLIB
class HNSWVectorDB : public VectorDatabase {
private:
    int dimension;
    void* hnswIndex;
    size_t maxElements;
    size_t M;
    size_t efConstruction;
    size_t currentSize;
    std::vector<std::string> metadataStore;

public:
    HNSWVectorDB(int dimension, size_t maxElements = 10000, 
                 size_t M = 16, size_t efConstruction = 200);
    ~HNSWVectorDB() override;

    void addVectors(const std::vector<std::vector<float>>& vectors, 
                    const std::vector<std::string>& metadata) override;
    std::vector<SearchResult> search(const std::vector<float>& query, int k) override;
    void saveIndex(const std::string& path) override;
    void loadIndex(const std::string& path) override;
    size_t size() const override;
    std::string getMetadata(size_t id) const override;

    void setEf(size_t ef);
};
#else
class HNSWVectorDB : public VectorDatabase {
private:
    int dimension;
    void* hnswIndex;
    size_t maxElements;
    size_t M;
    size_t efConstruction;
    size_t currentSize;
    std::vector<std::string> metadataStore;

public:
    HNSWVectorDB(int dimension, size_t maxElements = 10000, 
                 size_t M = 16, size_t efConstruction = 200);
    ~HNSWVectorDB() override;
    void addVectors(const std::vector<std::vector<float>>&, const std::vector<std::string>&) override;
    std::vector<SearchResult> search(const std::vector<float>&, int) override;
    void saveIndex(const std::string&) override;
    void loadIndex(const std::string&) override;
    size_t size() const override;
    std::string getMetadata(size_t) const override;
    void setEf(size_t ef);
};
#endif

class AnnoyVectorDB : public VectorDatabase {
private:
    int dimension;
    void* annoyIndex;
    int nTrees;
    bool isBuilt;
    std::vector<std::string> metadataStore;

public:
    AnnoyVectorDB(int dimension, int nTrees = 10);
    ~AnnoyVectorDB() override;

    void addVectors(const std::vector<std::vector<float>>& vectors, 
                    const std::vector<std::string>& metadata) override;
    std::vector<SearchResult> search(const std::vector<float>& query, int k) override;
    void saveIndex(const std::string& path) override;
    void loadIndex(const std::string& path) override;
    size_t size() const override;
    std::string getMetadata(size_t id) const override;

    void build();
};

enum class DBType {
    IN_MEMORY,
    FAISS_FLAT,
    FAISS_IVF,
    HNSW,
    ANNOY
};

class VectorDBFactory {
public:
    static std::unique_ptr<VectorDatabase> createDB(
        DBType type,
        int dimension,
        const std::string& config = "");
};

#endif
