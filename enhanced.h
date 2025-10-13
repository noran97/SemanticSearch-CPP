#ifndef SEMANTIC_SEARCH_H
#define SEMANTIC_SEARCH_H

#include <string>
#include <vector>
#include <filesystem>
#include "vector_db.h"
#include <map>
// Structure to hold file information and embedding
struct FileInfo {
    std::string path;
    std::string filename;
    std::string fileType;
    std::string extractedText;
    std::vector<float> embedding;
    double similarity;
    size_t vectorId;  // ID in vector database
};

// Text extraction from various file formats
class TextExtractor {
public:
    std::string extractText(const std::string& filePath);
    
private:
    std::string getFileExtension(const std::string& filePath);
    std::string extractFromPDF(const std::string& filePath);
    std::string extractFromImage(const std::string& filePath);
    std::string extractFromWord(const std::string& filePath);
    std::string extractFromText(const std::string& filePath);
};

// Generate embeddings using llama-embedding
class EmbeddingGenerator {
public:
    EmbeddingGenerator(const std::string& modelPath, const std::string& executablePath);
    std::vector<float> generateEmbedding(const std::string& text);
    int getEmbeddingDimension() const { return embeddingDimension; }
    
private:
    std::string modelPath;
    std::string executablePath;
    int embeddingDimension;
    
    std::vector<float> generateLlamaEmbedding(const std::string& text);
    std::vector<float> parseEmbeddingOutput(const std::string& output);
    std::vector<float> simpleTFIDFEmbedding(const std::string& text);
    std::string escapeForShell(const std::string& text);
    void detectEmbeddingDimension();
};

// Main semantic search engine with Vector DB
class SemanticSearchEngine {
public:
    SemanticSearchEngine(const std::string& modelPath, const std::string& executablePath,DBType dbType);
    void indexDirectory(const std::string& directoryPath, bool recursive = true);
    std::vector<FileInfo> searchSimilarFiles(const std::string& queryFilePath, int topK = 5);
    std::vector<FileInfo> searchByText(const std::string& queryText, int topK = 5);
    
    void saveIndex(const std::string& indexPath);
    void loadIndex(const std::string& indexPath);
    
    size_t getIndexedFileCount() const { return fileInfoMap.size(); }
    DBType getDBType() const { return dbType; }
    
private:
std::vector<FileInfo> indexedFiles;
    TextExtractor textExtractor;
    EmbeddingGenerator embeddingGenerator;
    std::unique_ptr<VectorDatabase> vectorDB;
    std::map<size_t, FileInfo> fileInfoMap;  // Maps vector ID to file info
    DBType dbType;
    
    double cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b);
    void processFile(const std::filesystem::directory_entry& entry);
    std::vector<FileInfo> convertSearchResults(const std::vector<SearchResult>& results);
};

#endif // SEMANTIC_SEARCH_H
