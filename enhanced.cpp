#include "enhanced.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <regex>
#include <map>
#include <set>
#include <unistd.h> 
// Poppler for PDF
#include <poppler/cpp/poppler-document.h>
#include <poppler/cpp/poppler-page.h>

// Tesseract & OpenCV for images
#include <tesseract/baseapi.h>
#include <leptonica/allheaders.h>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;

// ============== TextExtractor Implementation ==============

std::string TextExtractor::extractText(const std::string& filePath) {
    std::string ext = getFileExtension(filePath);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    
    if (ext == ".pdf") {
        return extractFromPDF(filePath);
    } else if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".tiff") {
        return extractFromImage(filePath);
    } else if (ext == ".doc" || ext == ".docx") {
        return extractFromWord(filePath);
    } else if (ext == ".txt") {
        return extractFromText(filePath);
    }
    
    return "";
}

std::string TextExtractor::getFileExtension(const std::string& filePath) {
    size_t dotPos = filePath.find_last_of('.');
    if (dotPos != std::string::npos) {
        return filePath.substr(dotPos);
    }
    return "";
}

std::string TextExtractor::extractFromPDF(const std::string& filePath) {
    std::string allText;
    try {
        auto doc = poppler::document::load_from_file(filePath);
        if (!doc) {
            std::cerr << "Failed to load PDF: " << filePath << std::endl;
            return "";
        }
        
        int pages = doc->pages();
        for (int i = 0; i < pages; ++i) {
            auto page = doc->create_page(i);
            if (page) {
                std::string pageText = page->text().to_latin1();
                allText += pageText + "\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "PDF extraction error: " << e.what() << std::endl;
        return "";
    }
    return allText;
}

std::string TextExtractor::extractFromImage(const std::string& filePath) {
    try {
        tesseract::TessBaseAPI* tess = new tesseract::TessBaseAPI();
        if (tess->Init(NULL, "eng")) {
            std::cerr << "Could not initialize tesseract" << std::endl;
            delete tess;
            return "";
        }
        
        cv::Mat image = cv::imread(filePath);
        if (image.empty()) {
            std::cerr << "Could not load image: " << filePath << std::endl;
            tess->End();
            delete tess;
            return "";
        }
        
        cv::Mat processed;
        cv::cvtColor(image, processed, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(processed, processed, cv::Size(3, 3), 0);
        cv::threshold(processed, processed, 0, 255, cv::THRESH_BINARY + cv::THRESH_OTSU);
        
        std::string tempPath = "/tmp/ocr_temp.png";
        cv::imwrite(tempPath, processed);
        
        Pix* pix = pixRead(tempPath.c_str());
        if (!pix) {
            std::cerr << "Could not read processed image" << std::endl;
            tess->End();
            delete tess;
            return "";
        }
        
        tess->SetImage(pix);
        char* outText = tess->GetUTF8Text();
        std::string result = outText ? std::string(outText) : "";
        
        delete[] outText;
        pixDestroy(&pix);
        tess->End();
        delete tess;
        fs::remove(tempPath);
        
        return result;
    } catch (const std::exception& e) {
        std::cerr << "Image extraction error: " << e.what() << std::endl;
        return "";
    }
}

std::string TextExtractor::extractFromWord(const std::string& filePath) {
    try {
        std::string command = "antiword \"" + filePath + "\" 2>/dev/null";
        FILE* pipe = popen(command.c_str(), "r");
        if (!pipe) {
            command = "docx2txt \"" + filePath + "\" - 2>/dev/null";
            pipe = popen(command.c_str(), "r");
            if (!pipe) return "";
        }
        
        std::string result;
        char buffer[128];
        while (fgets(buffer, sizeof(buffer), pipe)) {
            result += buffer;
        }
        pclose(pipe);
        return result;
    } catch (const std::exception& e) {
        std::cerr << "Word extraction error: " << e.what() << std::endl;
        return "";
    }
}

std::string TextExtractor::extractFromText(const std::string& filePath) {
    std::ifstream file(filePath);
    if (!file.is_open()) {
        std::cerr << "Could not open text file: " << filePath << std::endl;
        return "";
    }
    
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

// ============== EmbeddingGenerator Implementation ==============

EmbeddingGenerator::EmbeddingGenerator(const std::string& modelPath, const std::string& executablePath)
    : modelPath(modelPath), executablePath(executablePath), embeddingDimension(512) {
    detectEmbeddingDimension();
}

void EmbeddingGenerator::detectEmbeddingDimension() {
    std::cout << "Detecting embedding dimension..." << std::endl;
    std::vector<float> testEmbedding = generateEmbedding("test");
    if (!testEmbedding.empty()) {
        embeddingDimension = testEmbedding.size();
        std::cout << "Detected embedding dimension: " << embeddingDimension << std::endl;
    } else {
        std::cout << "Using default dimension: " << embeddingDimension << std::endl;
    }
}

std::vector<float> EmbeddingGenerator::generateEmbedding(const std::string& text) {
    return generateLlamaEmbedding(text);
}

std::vector<float> EmbeddingGenerator::generateLlamaEmbedding(const std::string& text) {
    try {
        // Limit text to ~2000 characters (roughly 500 tokens) to avoid batch size issues
        std::string processedText = text;
        if (processedText.length() > 2000) {
            // Take first 1000 and last 1000 characters for better representation
            std::string first = processedText.substr(0, 1000);
            std::string last = processedText.substr(processedText.length() - 1000);
            processedText = first + " ... " + last;
            std::cout << "  Text truncated from " << text.length() 
                      << " to " << processedText.length() << " chars" << std::endl;
        }
        
        // Replace problematic characters
        std::string cleanText = processedText;
        std::replace(cleanText.begin(), cleanText.end(), '\n', ' ');
        std::replace(cleanText.begin(), cleanText.end(), '\r', ' ');
        
        // Remove multiple spaces
        std::regex multiSpace("\\s+");
        cleanText = std::regex_replace(cleanText, multiSpace, " ");
        
        std::string tempFile = "/tmp/embedding_input_" + std::to_string(getpid()) + ".txt";
        std::ofstream outFile(tempFile);
        if (!outFile.is_open()) {
            std::cerr << "Could not create temporary file for embedding input" << std::endl;
            return simpleTFIDFEmbedding(text);
        }
        outFile << cleanText;
        outFile.close();
        
        // Add context size limit and batch size parameters
        std::string command = executablePath + " -m " + modelPath + 
                            " -p \"$(cat " + tempFile + ")\" " +
                            "--embd-normalize 2 " +
                            "-c 512 " +  // Context size
                            "-b 512 " +  // Batch size
                            "--n-gpu-layers 0 " +  // Use CPU only for stability
                            "2>&1";
        
        FILE* pipe = popen(command.c_str(), "r");
        if (!pipe) {
            std::cerr << "Failed to execute llama-embedding command" << std::endl;
            fs::remove(tempFile);
            return simpleTFIDFEmbedding(text);
        }
        
        std::string output;
        char buffer[256];
        while (fgets(buffer, sizeof(buffer), pipe)) {
            output += buffer;
        }
        
        int returnCode = pclose(pipe);
        fs::remove(tempFile);
        
        if (returnCode != 0) {
            std::cerr << "llama-embedding command failed with code: " << returnCode << std::endl;
            std::cerr << "Falling back to TF-IDF..." << std::endl;
            return simpleTFIDFEmbedding(text);
        }
        
        std::vector<float> embedding = parseEmbeddingOutput(output);
        
        if (embedding.empty()) {
            std::cerr << "Failed to parse embedding, using TF-IDF fallback" << std::endl;
            return simpleTFIDFEmbedding(text);
        }
        
        return embedding;
        
    } catch (const std::exception& e) {
        std::cerr << "Error generating llama embedding: " << e.what() << std::endl;
        return simpleTFIDFEmbedding(text);
    }
}

std::string EmbeddingGenerator::escapeForShell(const std::string& text) {
    std::string escaped;
    for (char c : text) {
        if (c == '"' || c == '\\' || c == '$' || c == '`') {
            escaped += '\\';
        }
        escaped += c;
    }
    return escaped;
}

std::vector<float> EmbeddingGenerator::parseEmbeddingOutput(const std::string& output) {
    std::vector<float> embedding;
    
    std::istringstream iss(output);
    std::string line;
    
    while (std::getline(iss, line)) {
        if (line.find("embedding") != std::string::npos) {
            size_t colonPos = line.find(':');
            if (colonPos != std::string::npos) {
                std::string valueStr = line.substr(colonPos + 1);
                try {
                    float value = std::stof(valueStr);
                    embedding.push_back(value);
                } catch (...) {}
            }
        }
    }
    
    if (embedding.empty()) {
        size_t startBracket = output.find('[');
        size_t endBracket = output.find(']');
        
        if (startBracket != std::string::npos && endBracket != std::string::npos) {
            std::string arrayContent = output.substr(startBracket + 1, endBracket - startBracket - 1);
            std::istringstream arrayStream(arrayContent);
            std::string token;
            
            while (std::getline(arrayStream, token, ',')) {
                try {
                    float value = std::stof(token);
                    embedding.push_back(value);
                } catch (...) {}
            }
        }
    }
    
    return embedding;
}

std::vector<float> EmbeddingGenerator::simpleTFIDFEmbedding(const std::string& text) {
    std::vector<float> embedding(embeddingDimension, 0.0f);
    
    std::string lowerText = text;
    std::transform(lowerText.begin(), lowerText.end(), lowerText.begin(), ::tolower);
    lowerText = std::regex_replace(lowerText, std::regex("[^a-z0-9\\s]"), " ");
    
    std::istringstream iss(lowerText);
    std::vector<std::string> words;
    std::string word;
    while (iss >> word) {
        if (word.length() > 2) {
            words.push_back(word);
        }
    }
    
    int halfDim = embeddingDimension / 2;
    for (size_t i = 0; i < lowerText.length() - 2; ++i) {
        std::string trigram = lowerText.substr(i, 3);
        size_t hash = std::hash<std::string>{}(trigram);
        embedding[hash % halfDim] += 1.0f;
    }
    
    std::map<std::string, int> wordFreq;
    for (const auto& w : words) {
        wordFreq[w]++;
    }
    
    for (const auto& pair : wordFreq) {
        size_t hash = std::hash<std::string>{}(pair.first);
        embedding[halfDim + (hash % halfDim)] += static_cast<float>(pair.second);
    }
    
    float norm = 0.0f;
    for (float val : embedding) {
        norm += val * val;
    }
    norm = std::sqrt(norm);
    
    if (norm > 0.0f) {
        for (float& val : embedding) {
            val /= norm;
        }
    }
    
    return embedding;
}

// ============== SemanticSearchEngine Implementation ==============

SemanticSearchEngine::SemanticSearchEngine(
    const std::string& modelPath, 
    const std::string& executablePath,
    DBType dbType)
    : embeddingGenerator(modelPath, executablePath), dbType(dbType) {
    
    int dimension = embeddingGenerator.getEmbeddingDimension();
    vectorDB = VectorDBFactory::createDB(dbType, dimension);
    
    std::cout << "Initialized SemanticSearchEngine with ";
    switch(dbType) {
        case DBType::FAISS_FLAT: std::cout << "FAISS (Flat)"; break;
        case DBType::FAISS_IVF: std::cout << "FAISS (IVF)"; break;
        case DBType::HNSW: std::cout << "HNSW"; break;
        case DBType::IN_MEMORY: std::cout << "In-Memory"; break;
        default: std::cout << "Unknown"; break;
    }
    std::cout << " vector database" << std::endl;
}

void SemanticSearchEngine::indexDirectory(const std::string& directoryPath, bool recursive) {
    std::cout << "Indexing directory: " << directoryPath << std::endl;
    
    try {
        if (recursive) {
            for (const auto& entry : fs::recursive_directory_iterator(directoryPath)) {
                if (entry.is_regular_file()) {
                    processFile(entry);
                }
            }
        } else {
            for (const auto& entry : fs::directory_iterator(directoryPath)) {
                if (entry.is_regular_file()) {
                    processFile(entry);
                }
            }
        }
        
        std::cout << "\nIndexing completed! Total files indexed: " 
                  << fileInfoMap.size() << std::endl;
                  
    } catch (const std::exception& e) {
        std::cerr << "Error while indexing directory: " << e.what() << std::endl;
    }
}

void SemanticSearchEngine::processFile(const fs::directory_entry& entry) {
    std::string filePath = entry.path().string();
    std::string ext = entry.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    
    if (ext != ".pdf" && ext != ".jpg" && ext != ".jpeg" && 
        ext != ".png" && ext != ".bmp" && ext != ".tiff" &&
        ext != ".doc" && ext != ".docx" && ext != ".txt") {
        return;
    }
    
    std::cout << "Processing: " << filePath << std::endl;
    
    FileInfo fileInfo;
    fileInfo.path = filePath;
    fileInfo.filename = entry.path().filename().string();
    fileInfo.fileType = ext;
    
    fileInfo.extractedText = textExtractor.extractText(filePath);
    
    if (fileInfo.extractedText.empty()) {
        std::cout << "  No text extracted, skipping." << std::endl;
        return;
    }
    
    std::cout << "  Generating embedding..." << std::endl;
    fileInfo.embedding = embeddingGenerator.generateEmbedding(fileInfo.extractedText);
    
    if (fileInfo.embedding.empty()) {
        std::cout << "  Failed to generate embedding, skipping." << std::endl;
        return;
    }
    
    // Add to vector database
    size_t vectorId = vectorDB->size();
    fileInfo.vectorId = vectorId;
    
    std::vector<std::vector<float>> vectors = {fileInfo.embedding};
    std::vector<std::string> metadata = {filePath};
    
    vectorDB->addVectors(vectors, metadata);
    fileInfoMap[vectorId] = fileInfo;
    
    std::cout << "  Indexed successfully. Text length: " 
              << fileInfo.extractedText.length() 
              << ", Embedding dim: " << fileInfo.embedding.size()
              << ", Vector ID: " << vectorId << std::endl;
}

std::vector<FileInfo> SemanticSearchEngine::searchSimilarFiles(
    const std::string& queryFilePath, int topK) {
    
    std::cout << "Searching for files similar to: " << queryFilePath << std::endl;
    
    std::string queryText = textExtractor.extractText(queryFilePath);
    if (queryText.empty()) {
        std::cerr << "Could not extract text from query file" << std::endl;
        return {};
    }
    
    return searchByText(queryText, topK);
}

std::vector<FileInfo> SemanticSearchEngine::searchByText(
    const std::string& queryText, int topK) {
    
    std::cout << "Generating embedding for query..." << std::endl;
    std::vector<float> queryEmbedding = embeddingGenerator.generateEmbedding(queryText);
    
    if (queryEmbedding.empty()) {
        std::cerr << "Failed to generate query embedding" << std::endl;
        return {};
    }
    
    // Search using vector database
    std::vector<SearchResult> searchResults = vectorDB->search(queryEmbedding, topK);
    
    return convertSearchResults(searchResults);
}

std::vector<FileInfo> SemanticSearchEngine::convertSearchResults(
    const std::vector<SearchResult>& results) {
    
    std::vector<FileInfo> fileResults;
    
    for (const auto& result : results) {
        auto it = fileInfoMap.find(result.id);
        if (it != fileInfoMap.end()) {
            FileInfo fileInfo = it->second;
            fileInfo.similarity = result.similarity;
            fileResults.push_back(fileInfo);
        }
    }
    
    return fileResults;
}

double SemanticSearchEngine::cosineSimilarity(
    const std::vector<float>& a, 
    const std::vector<float>& b) {
    
    if (a.size() != b.size() || a.empty()) {
        return 0.0;
    }
    
    double dotProduct = 0.0;
    double normA = 0.0;
    double normB = 0.0;
    
    for (size_t i = 0; i < a.size(); ++i) {
        dotProduct += a[i] * b[i];
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }
    
    normA = std::sqrt(normA);
    normB = std::sqrt(normB);
    
    if (normA == 0.0 || normB == 0.0) {
        return 0.0;
    }
    
    return dotProduct / (normA * normB);
}

void SemanticSearchEngine::saveIndex(const std::string& indexPath) {
    try {
        // Save vector database first
        std::cout << "Saving vector database..." << std::endl;
        std::string vectorDBPath = indexPath + ".vectordb";
        vectorDB->saveIndex(vectorDBPath);
        std::cout << "✓ Vector database saved" << std::endl;
        
        // Save file info map
        std::cout << "Saving file metadata..." << std::endl;
        std::ofstream file(indexPath, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Could not open index file for writing: " + indexPath);
        }
        
        // Write DB type
        int dbTypeInt = static_cast<int>(dbType);
        file.write(reinterpret_cast<const char*>(&dbTypeInt), sizeof(dbTypeInt));
        
        // Write number of files
        size_t numFiles = fileInfoMap.size();
        file.write(reinterpret_cast<const char*>(&numFiles), sizeof(numFiles));
        
        for (const auto& pair : fileInfoMap) {
            const FileInfo& fileInfo = pair.second;
            
            // Write vector ID
            file.write(reinterpret_cast<const char*>(&fileInfo.vectorId), sizeof(fileInfo.vectorId));
            
            // Write path
            size_t pathLen = fileInfo.path.length();
            file.write(reinterpret_cast<const char*>(&pathLen), sizeof(pathLen));
            file.write(fileInfo.path.c_str(), pathLen);
            
            // Write filename
            size_t nameLen = fileInfo.filename.length();
            file.write(reinterpret_cast<const char*>(&nameLen), sizeof(nameLen));
            file.write(fileInfo.filename.c_str(), nameLen);
            
            // Write fileType
            size_t typeLen = fileInfo.fileType.length();
            file.write(reinterpret_cast<const char*>(&typeLen), sizeof(typeLen));
            file.write(fileInfo.fileType.c_str(), typeLen);
            
            // Write extracted text length and text (limit to 10KB to avoid issues)
            std::string limitedText = fileInfo.extractedText;
            if (limitedText.length() > 10000) {
                limitedText = limitedText.substr(0, 10000);
            }
            size_t textLen = limitedText.length();
            file.write(reinterpret_cast<const char*>(&textLen), sizeof(textLen));
            file.write(limitedText.c_str(), textLen);
        }
        
        file.close();
        std::cout << "✓ File metadata saved" << std::endl;
        std::cout << "✓ Index fully saved to: " << indexPath << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error saving index: " << e.what() << std::endl;
        throw;
    }
}

void SemanticSearchEngine::loadIndex(const std::string& indexPath) {
    // Load file info map
    std::ifstream file(indexPath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open index file for reading");
    }
    
    // Read DB type
    int dbTypeInt;
    file.read(reinterpret_cast<char*>(&dbTypeInt), sizeof(dbTypeInt));
    DBType loadedDBType = static_cast<DBType>(dbTypeInt);
    
    if (loadedDBType != dbType) {
        std::cerr << "Warning: Loaded DB type differs from initialized DB type" << std::endl;
    }
    
    // Read number of files
    size_t numFiles;
    file.read(reinterpret_cast<char*>(&numFiles), sizeof(numFiles));
    
    fileInfoMap.clear();
    
    for (size_t i = 0; i < numFiles; ++i) {
        FileInfo fileInfo;
        
        // Read vector ID
        file.read(reinterpret_cast<char*>(&fileInfo.vectorId), sizeof(fileInfo.vectorId));
        
        // Read path
        size_t pathLen;
        file.read(reinterpret_cast<char*>(&pathLen), sizeof(pathLen));
        fileInfo.path.resize(pathLen);
        file.read(&fileInfo.path[0], pathLen);
        
        // Read filename
        size_t nameLen;
        file.read(reinterpret_cast<char*>(&nameLen), sizeof(nameLen));
        fileInfo.filename.resize(nameLen);
        file.read(&fileInfo.filename[0], nameLen);
        
        // Read fileType
        size_t typeLen;
        file.read(reinterpret_cast<char*>(&typeLen), sizeof(typeLen));
        fileInfo.fileType.resize(typeLen);
        file.read(&fileInfo.fileType[0], typeLen);
        
        // Read extracted text
        size_t textLen;
        file.read(reinterpret_cast<char*>(&textLen), sizeof(textLen));
        fileInfo.extractedText.resize(textLen);
        file.read(&fileInfo.extractedText[0], textLen);
        
        fileInfoMap[fileInfo.vectorId] = fileInfo;
    }
    
    file.close();
    
    // Load vector database
    std::string vectorDBPath = indexPath + ".vectordb";
    vectorDB->loadIndex(vectorDBPath);
    
    std::cout << "Index loaded from: " << indexPath << std::endl;
    std::cout << "Loaded " << fileInfoMap.size() << " files" << std::endl;
}
