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

// Structure to hold search results
struct SearchResult {
    size_t id;
    float distance;
    float similarity;
    std::string metadata;
};

// Base class interface for all vector databases
class VectorDatabase {
public:
    virtual ~VectorDatabase() = default;

    /**
     * @brief Adds a batch of vectors and corresponding metadata to the database.
     */
    virtual void addVectors(const std::vector<std::vector<float>>& vectors, 
                            const std::vector<std::string>& metadata) = 0;

    /**
     * @brief Performs a k-nearest neighbor search for the given query vector.
     */
    virtual std::vector<SearchResult> search(const std::vector<float>& query, int k) = 0;

    /**
     * @brief Saves the index structure to disk.
     */
    virtual void saveIndex(const std::string& path) = 0;

    /**
     * @brief Loads the index structure from disk.
     */
    virtual void loadIndex(const std::string& path) = 0;

    /**
     * @brief Returns the number of vectors currently stored in the index.
     */
    virtual size_t size() const = 0;

    /**
     * @brief Retrieves the metadata associated with a specific vector ID.
     */
    virtual std::string getMetadata(size_t id) const = 0;
};

/**
 * @brief Simple vector database implementation using brute-force search and in-memory storage.
 */
class InMemoryVectorDB : public VectorDatabase {
private:
    int dimension;
    std::vector<std::vector<float>> vectors;
    std::vector<std::string> metadataStore;

    /**
     * @brief Calculates the cosine similarity between two vectors.
     */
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
/**
 * @brief Vector database implementation using the FAISS library.
 */
class FAISSVectorDB : public VectorDatabase {
private:
    int dimension;      
    faiss::Index* faissIndex; // The main FAISS index pointer
    std::string indexType;
    std::vector<std::string> metadataStore;

    void createIndex();
    
    void debugPrintVectorStats();
            
    // Members for training IVF indexes
    std::vector<float> trainingVectors; 
    std::vector<std::string> pendingMetadata; 
 
public:
    bool isTrained; // Required for IVF indexes
    faiss::IndexFlat* quantizer; // Required for IVF indexes
    
    FAISSVectorDB(int dimension, const std::string& indexType = "Flat");
    ~FAISSVectorDB() override;
    
    // Public getter for dimension
    int getDimension() const { return dimension; }
    
    // Public getter for the FAISS index
    faiss::Index* getFAISSIndex() const { 
        return faissIndex; 
    }

    void addVectors(const std::vector<std::vector<float>>& vectors, 
                    const std::vector<std::string>& metadata) override;
    std::vector<SearchResult> search(const std::vector<float>& query, int k) override;
    void saveIndex(const std::string& path) override;
    void loadIndex(const std::string& path) override;
    size_t size() const override;
    std::string getMetadata(size_t id) const override;
};
#else
/**
 * @brief FAISS stub class when USE_FAISS is not defined.
 */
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
    
    int getDimension() const { return dimension; }
    void* getFAISSIndex() const { return faissIndex; }

    void addVectors(const std::vector<std::vector<float>>&, const std::vector<std::string>&) override;
    std::vector<SearchResult> search(const std::vector<float>&, int) override;
    void saveIndex(const std::string&) override;
    void loadIndex(const std::string&) override;
    size_t size() const override;
    std::string getMetadata(size_t) const override;
};
#endif

#ifdef USE_HNSWLIB
/**
 * @brief Vector database implementation using the HNSWLIB library.
 */
class HNSWVectorDB : public VectorDatabase {
private:
    int dimension;
    std::unique_ptr<hnswlib::L2Space> space; // HNSWLIB requires a space
    std::unique_ptr<hnswlib::HierarchicalNSW> hnswIndex;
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
/**
 * @brief HNSWLIB stub class when USE_HNSWLIB is not defined.
 */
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

/**
 * @brief Vector database implementation using the Annoy library (stubbed).
 * Note: Annoy is typically a separate dependency, treated as stubbed here.
 */
class AnnoyVectorDB : public VectorDatabase {
private:
    int dimension;
    void* annoyIndex; // Placeholder for AnnoyIndex object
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

// Enum to specify the type of vector database to create
enum class DBType {
    IN_MEMORY,
    FAISS_FLAT,
    FAISS_IVF,
    HNSW,
    ANNOY
};

// Factory class for creating VectorDatabase instances
class VectorDBFactory {
public:
    static std::unique_ptr<VectorDatabase> createDB(
        DBType type,
        int dimension,
        const std::string& config = "");
};

#endif // VECTOR_DB_H
