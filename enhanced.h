#ifndef ENHANCED_H
#define ENHANCED_H

#include "vector_db.h"
#include <string>
#include <vector>
#include <map>
#include <filesystem>
#include <memory>

namespace fs = std::filesystem;

// ============== Text Extractor ==============

class TextExtractor {
public:
    std::string extractText(const std::string& filePath);
std::pair<std::string, std::vector<std::pair<int, size_t>>> extractFromPDFWithPages(const std::string& filePath);  
std::string extractFromImageWithLanguage(const std::string& filePath, const std::string& languages);
    std::string extractPageWithOCR(const std::string& pdfPath, int pageNum) ;  
private:

    std::string getFileExtension(const std::string& filePath);
    std::string extractFromPDF(const std::string& filePath);
    std::string extractFromImage(const std::string& filePath);
    std::string extractFromWord(const std::string& filePath);
    std::string extractFromText(const std::string& filePath);
    
};

// ============== Text Chunker ==============

struct TextChunk {
    std::string text;
    size_t startPos;
    size_t endPos;
    size_t chunkIndex;
};

class TextChunker {
public:
    TextChunker(size_t chunkSize = 500, size_t overlap = 50);
    
    std::vector<TextChunk> chunkText(const std::string& text);
    
private:
    size_t chunkSize;
    size_t overlap;
    
    size_t findSentenceBoundary(const std::string& text, size_t pos, bool forward);
    bool isSentenceBoundary(char c);
};

// ============== Embedding Generator ==============

class EmbeddingGenerator {
public:
    EmbeddingGenerator(const std::string& modelPath, const std::string& executablePath);
    
    std::vector<float> generateEmbedding(const std::string& text);
    int getEmbeddingDimension() const { return embeddingDimension; }
    void testEmbeddings();
    
private:
    std::string modelPath;
    std::string executablePath;
    int embeddingDimension;
    
    void detectEmbeddingDimension();
    std::vector<float> generateLlamaEmbedding(const std::string& text);
    std::vector<float> simpleTFIDFEmbedding(const std::string& text);
    std::vector<float> parseEmbeddingOutput(const std::string& output);
    std::vector<float> parseArrayContent(const std::string& content);
    std::string escapeForShell(const std::string& text);
    std::string sanitizeTextForShell(const std::string& text);
};

// ============== File Info Structure ==============

struct ChunkInfo {
    size_t chunkIndex;
    size_t startPos;
    size_t endPos;
    std::string chunkText;
    std::vector<float> embedding;
    float similarity = 0.0f;
    size_t vectorId = 0;
    
    // NEW: Page tracking
    int pageNumber = -1;
    int startPage = -1;
    int endPage = -1;
};
struct FileInfo {
    std::string path;
    std::string filename;
    std::string fileType;
    std::string extractedText;
    std::vector<float> embedding;
    std::vector<ChunkInfo> chunks;
    float similarity = 0.0f;
    size_t vectorId = 0;
    std::vector<std::pair<int, size_t>> pagePositions; // page number -> character position
};

// ============== Semantic Search Engine ==============

class SemanticSearchEngine {
public:
    SemanticSearchEngine(
        const std::string& modelPath,
        const std::string& executablePath,
        DBType dbType = DBType::FAISS_FLAT,
        bool useChunking = true,
        size_t chunkSize = 500,
        size_t chunkOverlap = 50
    );
    
    void indexDirectory(const std::string& directoryPath, bool recursive = false);
    std::vector<FileInfo> searchSimilarFiles(const std::string& queryFilePath, int topK = 5);
    std::vector<FileInfo> searchByText(const std::string& queryText, int topK = 5);
    
    void saveIndex(const std::string& indexPath);
    void loadIndex(const std::string& indexPath);
    
private:
    TextExtractor textExtractor;
    EmbeddingGenerator embeddingGenerator;
    TextChunker textChunker;
    std::unique_ptr<VectorDatabase> vectorDB;
    DBType dbType;
    bool useChunking;
    
    std::map<size_t, FileInfo> fileInfoMap;  // fileId -> FileInfo
    std::map<size_t, std::pair<size_t, size_t>> vectorToChunkMap;  // vectorId -> (fileId, chunkIndex)
    size_t nextFileId = 0;
    
    void processFile(const fs::directory_entry& entry);
    void processFileWithChunking(const fs::directory_entry& entry, FileInfo& fileInfo);
    void processFileWholeDocument(const fs::directory_entry& entry, FileInfo& fileInfo);
    
    std::vector<FileInfo> convertSearchResults(const std::vector<SearchResult>& results);
};

// ============== Utility Functions ==============

double cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b);

#endif // ENHANCED_H