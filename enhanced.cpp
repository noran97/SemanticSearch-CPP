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
#include <cstring>

// Poppler for PDF
#include <poppler/cpp/poppler-document.h>
#include <poppler/cpp/poppler-page.h>

// Tesseract & OpenCV for images
#include <tesseract/baseapi.h>
#include <leptonica/allheaders.h>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;

// ============== RAII Wrapper for FILE* ==============

class FilePtr {
public:
    explicit FilePtr(FILE* f) : file(f) {}
    ~FilePtr() { if (file) pclose(file); }
    
    FilePtr(const FilePtr&) = delete;
    FilePtr& operator=(const FilePtr&) = delete;
    
    FILE* get() const { return file; }
    operator bool() const { return file != nullptr; }
    FilePtr(FilePtr&& other) noexcept : file(other.file) {
        other.file = nullptr; // Steal the resource
    }
    
    // 2. ADD MOVE ASSIGNMENT OPERATOR
    FilePtr& operator=(FilePtr&& other) noexcept {
        if (this != &other) {
            // 1. Release our current resource (if any)
            if (file) pclose(file);
            
            // 2. Steal the resource from 'other'
            file = other.file;
            other.file = nullptr;
        }
        return *this;
    }
private:
    FILE* file;
};

// ============== TextChunker Implementation ==============

TextChunker::TextChunker(size_t chunkSize, size_t overlap)
    : chunkSize(chunkSize), overlap(overlap) {
    if (overlap >= chunkSize) {
        overlap = chunkSize / 2;
        std::cerr << "Warning: Overlap must be less than chunk size. Setting to " 
                  << overlap << std::endl;
    }
}

bool TextChunker::isSentenceBoundary(char c) {
    return c == '.' || c == '!' || c == '?' || c == '\n' || c == '\r';
}

size_t TextChunker::findSentenceBoundary(const std::string& text, size_t pos, bool forward) {
    if (pos >= text.length()) return text.length();
    
    if (forward) {
        // Search forward for sentence boundary
        for (size_t i = pos; i < std::min(pos + 100, text.length()); ++i) {
            if (isSentenceBoundary(text[i])) {
                // Skip whitespace after boundary
                while (i + 1 < text.length() && std::isspace(text[i + 1])) {
                    ++i;
                }
                return i + 1;
            }
        }
        return pos;
    } else {
        // Search backward for sentence boundary
        for (size_t i = pos; i > 0 && i > pos - 100; --i) {
            if (isSentenceBoundary(text[i])) {
                return i + 1;
            }
        }
        return pos;
    }
}

std::vector<TextChunk> TextChunker::chunkText(const std::string& text) {
    std::vector<TextChunk> chunks;
    
    if (text.empty()) {
        return chunks;
    }
    
    // If text is smaller than chunk size, return as single chunk
    if (text.length() <= chunkSize) {
        TextChunk chunk;
        chunk.text = text;
        chunk.startPos = 0;
        chunk.endPos = text.length();
        chunk.chunkIndex = 0;
        chunks.push_back(chunk);
        return chunks;
    }
    
    size_t currentPos = 0;
    size_t chunkIndex = 0;
    
    while (currentPos < text.length()) {
        TextChunk chunk;
        chunk.startPos = currentPos;
        chunk.chunkIndex = chunkIndex++;
        
        // Calculate end position
        size_t endPos = std::min(currentPos + chunkSize, text.length());
        
        // Try to break at sentence boundary if not at end
        if (endPos < text.length()) {
            endPos = findSentenceBoundary(text, endPos, false);
            if (endPos <= currentPos) {
                endPos = std::min(currentPos + chunkSize, text.length());
            }
        }
        
        chunk.endPos = endPos;
        chunk.text = text.substr(currentPos, endPos - currentPos);
        
        chunks.push_back(chunk);
        
        // Move to next chunk with overlap
        if (endPos >= text.length()) {
            break;
        }
        
        size_t nextPos = endPos - overlap;
        if (nextPos <= currentPos) {
            nextPos = currentPos + (chunkSize / 2);
        }
        
        // Adjust next position to sentence boundary
        nextPos = findSentenceBoundary(text, nextPos, true);
        
        currentPos = nextPos;
    }
    
    std::cout << "  Split into " << chunks.size() << " chunks" << std::endl;
    return chunks;
}

// ============== TextExtractor Implementation ==============

std::string TextExtractor::extractText(const std::string& filePath) {
    std::string ext = getFileExtension(filePath);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    
    if (ext == ".pdf") {
        // FIXED: extractFromPDFWithPages returns a pair, we only need the text
        return extractFromPDFWithPages(filePath).first;  // Get only the text part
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
std::string TextExtractor::extractPageWithOCR(const std::string& pdfPath, int pageNum) {
    try {
        // Convert PDF page to image using pdftoppm
        std::string outputPrefix = "/tmp/pdf_page_" + std::to_string(getpid()) + 
                                  "_" + std::to_string(pageNum);
        
        std::stringstream cmd;
        cmd << "pdftoppm -f " << (pageNum + 1) 
            << " -l " << (pageNum + 1)
            << " -r 300"  // 300 DPI for better OCR
            << " \"" << pdfPath << "\""
            << " \"" << outputPrefix << "\""
            << " 2>/dev/null";
        
        int ret = system(cmd.str().c_str());
        if (ret != 0) {
            return "";
        }
        
        // pdftoppm adds -1 suffix
        std::string imageFile = outputPrefix + "-1.ppm";
        
        // Check if file exists
        std::ifstream check(imageFile);
        if (!check.good()) {
            return "";
        }
        check.close();
        
        // OCR with Arabic support
        std::string ocrText = extractFromImageWithLanguage(imageFile, "ara+eng");
        
        // Clean up
        std::remove(imageFile.c_str());
        
        return ocrText;
        
    } catch (const std::exception& e) {
        return "";
    }
}

std::string TextExtractor::extractFromImageWithLanguage(
    const std::string& filePath, 
    const std::string& languages) {
    
    try {
        auto tess = std::make_unique<tesseract::TessBaseAPI>();
        
        // Initialize with Arabic + English
        if (tess->Init(NULL, languages.c_str())) {
            std::cerr << "Could not initialize tesseract with: " << languages << std::endl;
            return "";
        }
        
        // Use LSTM engine (better for Arabic)
        tess->SetVariable("tessedit_ocr_engine_mode", "1");
        tess->SetPageSegMode(tesseract::PSM_AUTO);
        
        // Load and preprocess image
        cv::Mat image = cv::imread(filePath);
        if (image.empty()) {
            return "";
        }
        
        cv::Mat processed;
        
        // Convert to grayscale
        cv::cvtColor(image, processed, cv::COLOR_BGR2GRAY);
        
        // Enhance contrast
        cv::Mat enhanced;
        cv::equalizeHist(processed, enhanced);
        
        // Denoise (important for Arabic)
        cv::fastNlMeansDenoising(enhanced, processed, 10, 7, 21);
        
        // Adaptive thresholding (better for varied lighting)
        cv::adaptiveThreshold(processed, processed, 255, 
                            cv::ADAPTIVE_THRESH_GAUSSIAN_C, 
                            cv::THRESH_BINARY, 11, 2);
        
        // Save processed image
        std::string tempPath = "/tmp/ocr_" + std::to_string(getpid()) + ".png";
        cv::imwrite(tempPath, processed);
        
        // Perform OCR
        Pix* pix = pixRead(tempPath.c_str());
        std::string result;
        
        if (pix) {
            tess->SetImage(pix);
            char* outText = tess->GetUTF8Text();
            if (outText) {
                result = std::string(outText);
                delete[] outText;
            }
            pixDestroy(&pix);
        }
        
        tess->End();
        std::remove(tempPath.c_str());
        
        return result;
        
    } catch (const std::exception& e) {
        return "";
    }
}

// Update existing extractFromImage
std::string TextExtractor::extractFromImage(const std::string& filePath) {
    return extractFromImageWithLanguage(filePath, "ara+eng");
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
                poppler::ustring pageUString = page->text();
                poppler::byte_array utf8_bytes = pageUString.to_utf8();
                std::string pageText(utf8_bytes.data(), utf8_bytes.size());
                allText += pageText + "\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "PDF extraction error: " << e.what() << std::endl;
        return "";
    }
    return allText;
}
std::pair<std::string, std::vector<std::pair<int, size_t>>> 
TextExtractor::extractFromPDFWithPages(const std::string& filePath) {
    std::string allText;
    std::vector<std::pair<int, size_t>> pagePositions;
    
    try {
        auto doc = poppler::document::load_from_file(filePath);
        if (!doc) {
            std::cerr << "Failed to load PDF: " << filePath << std::endl;
            return {allText, pagePositions};
        }
        
        int pages = doc->pages();
        std::cout << "  Extracting " << pages << " pages..." << std::endl;
        
        for (int i = 0; i < pages; ++i) {
            // Store page number and starting position BEFORE adding text
            size_t currentPos = allText.length();
            pagePositions.push_back({i + 1, currentPos});
            
            std::cout << "    Page " << (i + 1) << " starts at position " 
                     << currentPos << std::endl;
            
            auto page = doc->create_page(i);
            if (page) {
                poppler::ustring pageUString = page->text();
                poppler::byte_array utf8_bytes = pageUString.to_utf8();
                std::string pageText(utf8_bytes.data(), utf8_bytes.size());
                
                allText += pageText;
                
                // Add newline after each page
                if (i < pages - 1) {
                    allText += "\n";
                }
                
                std::cout << "    Page " << (i + 1) << " has " 
                         << pageText.length() << " characters" << std::endl;
            }
        }
        
        std::cout << "  Total text length: " << allText.length() << " characters" << std::endl;
        std::cout << "  Page positions stored: " << pagePositions.size() << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "PDF extraction error: " << e.what() << std::endl;
    }
    
    return {allText, pagePositions};
}
/*
std::string TextExtractor::extractFromImage(const std::string& filePath) {
    try {
        auto tess = std::make_unique<tesseract::TessBaseAPI>();
        if (tess->Init(NULL, "eng+ara")) {
            std::cerr << "Could not initialize tesseract" << std::endl;
            return "";
        }
        
        cv::Mat image = cv::imread(filePath);
        if (image.empty()) {
            std::cerr << "Could not load image: " << filePath << std::endl;
            return "";
        }
        
        cv::Mat processed;
        cv::cvtColor(image, processed, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(processed, processed, cv::Size(3, 3), 0);
        cv::threshold(processed, processed, 0, 255, cv::THRESH_BINARY + cv::THRESH_OTSU);
        
        // Use temp file with unique name
        std::string tempPath = (fs::temp_directory_path() / "ocr_temp.png").string();
        cv::imwrite(tempPath, processed);
        
        Pix* pix = pixRead(tempPath.c_str());
        std::string result;
        
        if (pix) {
            tess->SetImage(pix);
            char* outText = tess->GetUTF8Text();
            if (outText) {
                result = std::string(outText);
                delete[] outText;
            }
            pixDestroy(&pix);
        }
        
        tess->End();
        fs::remove(tempPath);
        
        return result;
    } catch (const std::exception& e) {
        std::cerr << "Image extraction error: " << e.what() << std::endl;
        return "";
    }
}
*/
std::string TextExtractor::extractFromWord(const std::string& filePath) {
    try {
        std::string command = "antiword \"" + filePath + "\" 2>/dev/null";
        FilePtr pipe(popen(command.c_str(), "r"));
        
        if (!pipe) {
            command = "docx2txt \"" + filePath + "\" - 2>/dev/null";
            pipe = FilePtr(popen(command.c_str(), "r"));
            if (!pipe) return "";
        }
        
        std::string result;
        char buffer[128];
        while (fgets(buffer, sizeof(buffer), pipe.get())) {
            result += buffer;
        }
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
    
    std::vector<float> testEmbedding = generateLlamaEmbedding("test");
    
    if (!testEmbedding.empty()) {
        embeddingDimension = testEmbedding.size();
        std::cout << "✓ Detected embedding dimension: " << embeddingDimension << std::endl;
    } else {
        std::cerr << "⚠ Failed to detect dimension, using default: " << embeddingDimension << std::endl;
    }
}

std::vector<float> EmbeddingGenerator::generateEmbedding(const std::string& text) {
    return generateLlamaEmbedding(text);
}

// UTF-8 aware sanitization
std::string EmbeddingGenerator::sanitizeTextForShell(const std::string& text) {
    std::string sanitized;
    sanitized.reserve(text.length());
    
    for (size_t i = 0; i < text.length(); ++i) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        
        // Handle UTF-8 multibyte sequences (preserve them)
        if (c >= 0x80) {
            // Start of UTF-8 multibyte sequence
            sanitized += c;
            
            // Determine sequence length
            int seqLen = 0;
            if ((c & 0xE0) == 0xC0) seqLen = 1;      // 2-byte sequence
            else if ((c & 0xF0) == 0xE0) seqLen = 2; // 3-byte sequence
            else if ((c & 0xF8) == 0xF0) seqLen = 3; // 4-byte sequence
            
            // Copy continuation bytes
            for (int j = 0; j < seqLen && i + 1 < text.length(); ++j) {
                ++i;
                sanitized += text[i];
            }
        }
        // Handle ASCII control characters
        else if (c < 32 || c == 127) {
            sanitized += ' ';
        }
        // Keep safe ASCII characters
        else {
            sanitized += c;
        }
    }
    
    return sanitized;
}

// Shell escape - only escape ASCII special characters
std::string EmbeddingGenerator::escapeForShell(const std::string& text) {
    std::string escaped;
    escaped.reserve(text.length() * 1.2);
    
    for (size_t i = 0; i < text.length(); ++i) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        
        // Preserve UTF-8 multibyte sequences as-is
        if (c >= 0x80) {
            escaped += c;
            
            // Determine sequence length and copy continuation bytes
            int seqLen = 0;
            if ((c & 0xE0) == 0xC0) seqLen = 1;
            else if ((c & 0xF0) == 0xE0) seqLen = 2;
            else if ((c & 0xF8) == 0xF0) seqLen = 3;
            
            for (int j = 0; j < seqLen && i + 1 < text.length(); ++j) {
                ++i;
                escaped += text[i];
            }
        }
        // Escape ASCII special characters only
        else if (c == '"') {
            escaped += "\\\"";
        } else if (c == '\\') {
            escaped += "\\\\";
        } else if (c == '$') {
            escaped += "\\$";
        } else if (c == '`') {
            escaped += "\\`";
        } else {
            escaped += c;
        }
    }
    
    return escaped;
}

std::vector<float> EmbeddingGenerator::generateLlamaEmbedding(const std::string& text) {
    try {
        // Trim whitespace
        std::string trimmedText = text;
        trimmedText.erase(0, trimmedText.find_first_not_of(" \t\n\r"));
        trimmedText.erase(trimmedText.find_last_not_of(" \t\n\r") + 1);
        
        if (trimmedText.empty()) {
            std::cerr << "Empty text, using fallback" << std::endl;
            return simpleTFIDFEmbedding(text);
        }
        
        // Limit text to ~1500 characters to avoid shell limits
        std::string processedText = trimmedText;
        if (processedText.length() > 1500) {
            processedText = processedText.substr(0, 750) + " ... " + 
                           processedText.substr(processedText.length() - 750);
        }
        
        // Sanitize and escape UTF-8 aware
        std::string cleanText = sanitizeTextForShell(processedText);
        
        // Remove multiple spaces
        std::regex multiSpace("  +");
        cleanText = std::regex_replace(cleanText, multiSpace, " ");
        cleanText.erase(0, cleanText.find_first_not_of(" "));
        cleanText.erase(cleanText.find_last_not_of(" ") + 1);
        
        if (cleanText.empty()) {
            std::cerr << "Text empty after cleaning" << std::endl;
            return simpleTFIDFEmbedding(text);
        }
        
        // Escape for shell
        std::string escapedText = escapeForShell(cleanText);
        
        // Build command
        std::string command = executablePath + 
                            " -m " + modelPath + 
                            " --embd-output-format array" +
                            " --embd-normalize 2" +
                            " -p \"" + escapedText + "\"" +
                            " -c 512 -b 512 --n-gpu-layers 0" +
                            " 2>&1";
        
        FilePtr pipe(popen(command.c_str(), "r"));
        if (!pipe) {
            std::cerr << "Failed to execute llama-embedding command" << std::endl;
            return simpleTFIDFEmbedding(text);
        }
        
        std::string output;
        char buffer[512];
        while (fgets(buffer, sizeof(buffer), pipe.get())) {
            output += buffer;
        }
        
        // Parse the embedding output
        std::vector<float> embedding = parseEmbeddingOutput(output);
        
        if (embedding.empty()) {
            std::cerr << "Failed to parse embedding output" << std::endl;
            return simpleTFIDFEmbedding(text);
        }
        
        return embedding;
        
    } catch (const std::exception& e) {
        std::cerr << "Error generating llama embedding: " << e.what() << std::endl;
        return simpleTFIDFEmbedding(text);
    }
}

std::vector<float> EmbeddingGenerator::parseEmbeddingOutput(const std::string& output) {
    std::vector<float> embedding;
    
    // Look for [[...]] format (batch output)
    size_t doubleStart = output.find("[[");
    size_t doubleEnd = output.rfind("]]");
    
    if (doubleStart != std::string::npos && doubleEnd != std::string::npos && 
        doubleEnd > doubleStart) {
        size_t innerStart = doubleStart + 2;
        size_t innerEnd = doubleEnd;
        std::string arrayContent = output.substr(innerStart, innerEnd - innerStart);
        return parseArrayContent(arrayContent);
    }
    
    // Look for [...] format (single output)
    size_t singleStart = output.find('[');
    size_t singleEnd = output.rfind(']');
    
    if (singleStart != std::string::npos && singleEnd != std::string::npos && 
        singleEnd > singleStart) {
        std::string arrayContent = output.substr(singleStart + 1, singleEnd - singleStart - 1);
        return parseArrayContent(arrayContent);
    }
    
    return embedding;
}

std::vector<float> EmbeddingGenerator::parseArrayContent(const std::string& content) {
    std::vector<float> embedding;
    std::stringstream ss(content);
    std::string token;
    
    while (std::getline(ss, token, ',')) {
        token.erase(0, token.find_first_not_of(" \t\n\r"));
        token.erase(token.find_last_not_of(" \t\n\r") + 1);
        
        if (token.empty()) continue;
        
        try {
            float value = std::stof(token);
            if (std::isfinite(value) && value >= -100.0f && value <= 100.0f) {
                embedding.push_back(value);
            }
        } catch (const std::exception& e) {
            // Skip invalid tokens
        }
    }
    
    return embedding;
}

std::vector<float> EmbeddingGenerator::simpleTFIDFEmbedding(const std::string& text) {
    std::vector<float> embedding(embeddingDimension, 0.0f);
    
    if (text.empty()) {
        std::cerr << "Warning: Empty text for TF-IDF embedding" << std::endl;
        for (size_t i = 0; i < embedding.size(); ++i) {
            embedding[i] = 0.001f * (i % 10);
        }
        return embedding;
    }
    
    // For non-ASCII text (like Arabic), use byte-level features
    bool hasNonASCII = false;
    for (unsigned char c : text) {
        if (c > 127) {
            hasNonASCII = true;
            break;
        }
    }
    
    if (hasNonASCII) {
        // UTF-8 byte trigrams
        for (size_t i = 0; i + 2 < text.length(); ++i) {
            std::string trigram = text.substr(i, 3);
            size_t hash = std::hash<std::string>{}(trigram);
            embedding[hash % embeddingDimension] += 1.0f;
        }
        
        // 4-grams for better Unicode coverage
        for (size_t i = 0; i + 3 < text.length(); ++i) {
            std::string fourgram = text.substr(i, 4);
            size_t hash = std::hash<std::string>{}(fourgram);
            embedding[hash % embeddingDimension] += 0.5f;
        }
    } else {
        // ASCII text processing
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
        
        // Character trigrams
        for (size_t i = 0; i + 2 < lowerText.length(); ++i) {
            std::string trigram = lowerText.substr(i, 3);
            size_t hash = std::hash<std::string>{}(trigram);
            embedding[hash % halfDim] += 1.0f;
        }
        
        // Word frequencies
        std::map<std::string, int> wordFreq;
        for (const auto& w : words) {
            wordFreq[w]++;
        }
        
        for (const auto& pair : wordFreq) {
            size_t hash = std::hash<std::string>{}(pair.first);
            embedding[halfDim + (hash % halfDim)] += static_cast<float>(pair.second);
        }
    }
    
    // Normalize with safety check
    float norm = 0.0f;
    for (float val : embedding) {
        norm += val * val;
    }
    norm = std::sqrt(norm);
    
    if (norm < 1e-10f) {
        std::cerr << "Warning: Zero norm in TF-IDF, using fallback" << std::endl;
        float baseValue = 1.0f / std::sqrt(static_cast<float>(embeddingDimension));
        size_t textHash = std::hash<std::string>{}(text);
        for (size_t i = 0; i < embedding.size(); ++i) {
            embedding[i] = baseValue * (1.0f + 0.1f * ((textHash + i) % 10));
        }
    } else {
        for (float& val : embedding) {
            val /= norm;
        }
    }
    
    return embedding;
}

void EmbeddingGenerator::testEmbeddings() {
    std::cout << "\n=== Testing Embedding Generation ===" << std::endl;
    
    std::vector<std::string> testTexts = {
        "artificial intelligence",
        "machine learning",
        "completely different topic about cooking"
    };
    
    std::vector<std::vector<float>> embeddings;
    
    for (const auto& text : testTexts) {
        std::cout << "\nText: \"" << text << "\"" << std::endl;
        auto emb = generateLlamaEmbedding(text);
        embeddings.push_back(emb);
        
        std::cout << "  Dimension: " << emb.size() << std::endl;
        std::cout << "  First 5 values: ";
        for (size_t i = 0; i < std::min(size_t(5), emb.size()); ++i) {
            std::cout << emb[i] << " ";
        }
        std::cout << std::endl;
    }
    
    std::cout << "\n=== Similarity Matrix ===" << std::endl;
    for (size_t i = 0; i < embeddings.size(); ++i) {
        for (size_t j = i + 1; j < embeddings.size(); ++j) {
            double sim = cosineSimilarity(embeddings[i], embeddings[j]);
            std::cout << "Similarity(\"" << testTexts[i] << "\", \"" 
                      << testTexts[j] << "\"): " << sim << std::endl;
        }
    }
}

// ============== SemanticSearchEngine Implementation ==============

SemanticSearchEngine::SemanticSearchEngine(
    const std::string& modelPath, 
    const std::string& executablePath,
    DBType dbType,
    bool useChunking,
    size_t chunkSize,
    size_t chunkOverlap)
    : embeddingGenerator(modelPath, executablePath), 
      textChunker(chunkSize, chunkOverlap),
      dbType(dbType), 
      useChunking(useChunking) {
    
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
    std::cout << "Chunking: " << (useChunking ? "enabled" : "disabled") << std::endl;
    if (useChunking) {
        std::cout << "Chunk size: " << chunkSize << ", Overlap: " << chunkOverlap << std::endl;
    }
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
    
    // FIXED: Special handling for PDFs to get page positions
    if (ext == ".pdf") {
        auto [text, pages] = textExtractor.extractFromPDFWithPages(filePath);
        fileInfo.extractedText = text;
        fileInfo.pagePositions = pages;
        
        std::cout << "  Extracted " << text.length() << " chars with " 
                  << pages.size() << " page positions" << std::endl;
    } else {
        fileInfo.extractedText = textExtractor.extractText(filePath);
        std::cout << "  Extracted " << fileInfo.extractedText.length() << " chars" << std::endl;
    }
    
    if (fileInfo.extractedText.empty()) {
        std::cout << "  No text extracted, skipping." << std::endl;
        return;
    }
    
    if (useChunking) {
        processFileWithChunking(entry, fileInfo);
    } else {
        processFileWholeDocument(entry, fileInfo);
    }
}

void SemanticSearchEngine::processFileWithChunking(
    const fs::directory_entry& entry, 
    FileInfo& fileInfo) {
    
    std::vector<TextChunk> textChunks = textChunker.chunkText(fileInfo.extractedText);
    
    if (textChunks.empty()) {
        std::cout << "  No chunks created, skipping." << std::endl;
        return;
    }
    
    std::cout << "  Created " << textChunks.size() << " chunks" << std::endl;
    std::cout << "  File has " << fileInfo.pagePositions.size() << " page positions" << std::endl;
    
    size_t fileId = nextFileId++;
    std::vector<std::vector<float>> embeddings;
    std::vector<std::string> metadata;
    
    for (auto& textChunk : textChunks) {
        std::cout << "  Processing chunk " << textChunk.chunkIndex 
                  << " (pos " << textChunk.startPos << "-" << textChunk.endPos 
                  << ", " << textChunk.text.length() << " chars)" << std::endl;
        
        std::vector<float> embedding = embeddingGenerator.generateEmbedding(textChunk.text);
        
        if (embedding.empty()) {
            std::cout << "    Failed to generate embedding, skipping chunk." << std::endl;
            continue;
        }
        
        ChunkInfo chunkInfo;
        chunkInfo.chunkIndex = textChunk.chunkIndex;
        chunkInfo.startPos = textChunk.startPos;
        chunkInfo.endPos = textChunk.endPos;
        chunkInfo.chunkText = textChunk.text;
        chunkInfo.embedding = embedding;
        chunkInfo.vectorId = vectorDB->size() + embeddings.size();
        
        // Initialize page numbers
        chunkInfo.pageNumber = -1;
        chunkInfo.startPage = -1;
        chunkInfo.endPage = -1;
        
        // Determine which page(s) this chunk belongs to
        if (!fileInfo.pagePositions.empty()) {
            for (size_t i = 0; i < fileInfo.pagePositions.size(); ++i) {
                int pageNum = fileInfo.pagePositions[i].first;
                size_t pageStart = fileInfo.pagePositions[i].second;
                size_t pageEnd;
                
                if (i + 1 < fileInfo.pagePositions.size()) {
                    pageEnd = fileInfo.pagePositions[i + 1].second;
                } else {
                    pageEnd = fileInfo.extractedText.length();
                }
                
                // Check if chunk is in this page
                if (chunkInfo.startPos >= pageStart && chunkInfo.startPos < pageEnd) {
                    chunkInfo.startPage = pageNum;
                    chunkInfo.pageNumber = pageNum;  // Use start page as primary page
                    std::cout << "    -> Chunk in page " << pageNum << std::endl;
                    break;  // Found the page, no need to continue
                }
            }
        }
        
        fileInfo.chunks.push_back(chunkInfo);
        embeddings.push_back(embedding);
        
        std::string metaStr = fileInfo.path + "|chunk:" + std::to_string(textChunk.chunkIndex);
        if (chunkInfo.pageNumber != -1) {
            metaStr += "|page:" + std::to_string(chunkInfo.pageNumber);
        }
        metadata.push_back(metaStr);
        
        vectorToChunkMap[chunkInfo.vectorId] = {fileId, textChunk.chunkIndex};
    }
    
    if (embeddings.empty()) {
        std::cout << "  No valid embeddings created, skipping file." << std::endl;
        return;
    }
    
    vectorDB->addVectors(embeddings, metadata);
    fileInfoMap[fileId] = fileInfo;
    
    std::cout << "  Indexed successfully with " << fileInfo.chunks.size() 
              << " chunks" << std::endl;
}

void SemanticSearchEngine::processFileWholeDocument(
    const fs::directory_entry& entry, 
    FileInfo& fileInfo) {
    
    std::cout << "  Generating embedding for whole document..." << std::endl;
    fileInfo.embedding = embeddingGenerator.generateEmbedding(fileInfo.extractedText);
    
    if (fileInfo.embedding.empty()) {
        std::cout << "  Failed to generate embedding, skipping." << std::endl;
        return;
    }
    
    size_t fileId = nextFileId++;
    size_t vectorId = vectorDB->size();
    fileInfo.vectorId = vectorId;
    
    std::vector<std::vector<float>> vectors = {fileInfo.embedding};
    std::vector<std::string> metadata = {fileInfo.path};
    
    vectorDB->addVectors(vectors, metadata);
    fileInfoMap[fileId] = fileInfo;
    
    std::cout << "  Indexed successfully. Embedding dim: " << fileInfo.embedding.size()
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
    // Get more results initially if using chunks to aggregate by file
    int searchK = useChunking ? topK * 5 : topK;
    std::vector<SearchResult> searchResults = vectorDB->search(queryEmbedding, searchK);
    
    return convertSearchResults(searchResults);
}

std::vector<FileInfo> SemanticSearchEngine::convertSearchResults(
    const std::vector<SearchResult>& results) {
    
    if (useChunking) {
        // Aggregate chunks by file
        std::map<size_t, FileInfo> fileResults;
        
        for (const auto& result : results) {
            auto it = vectorToChunkMap.find(result.id);
            if (it == vectorToChunkMap.end()) continue;
            
            size_t fileId = it->second.first;
            size_t chunkIndex = it->second.second;
            
            auto fileIt = fileInfoMap.find(fileId);
            if (fileIt == fileInfoMap.end()) continue;
            
            // Initialize file result if not exists
            if (fileResults.find(fileId) == fileResults.end()) {
                fileResults[fileId] = fileIt->second;
                fileResults[fileId].similarity = 0.0f;
            }
            
            // Update chunk similarity and track max similarity for file
            for (auto& chunk : fileResults[fileId].chunks) {
                if (chunk.chunkIndex == chunkIndex) {
                    chunk.similarity = result.similarity;
                    break;
                }
            }
            
            // Use max similarity across chunks as file similarity
            if (result.similarity > fileResults[fileId].similarity) {
                fileResults[fileId].similarity = result.similarity;
            }
        }
        
        // Convert map to vector and sort by similarity
        std::vector<FileInfo> sortedResults;
        for (auto& pair : fileResults) {
            sortedResults.push_back(pair.second);
        }
        
        std::sort(sortedResults.begin(), sortedResults.end(),
                  [](const FileInfo& a, const FileInfo& b) {
                      return a.similarity > b.similarity;
                  });
        
        return sortedResults;
        
    } else {
        // Direct file mapping (no chunks)
        std::vector<FileInfo> fileResults;
        
        for (const auto& result : results) {
            // Find file by matching vector ID
            for (auto& pair : fileInfoMap) {
                if (pair.second.vectorId == result.id) {
                    FileInfo fileInfo = pair.second;
                    fileInfo.similarity = result.similarity;
                    fileResults.push_back(fileInfo);
                    break;
                }
            }
        }
        
        return fileResults;
    }
}

void SemanticSearchEngine::saveIndex(const std::string& indexPath) {
    try {
        // Save vector database
        std::cout << "Saving vector database..." << std::endl;
        std::string vectorDBPath = indexPath + ".vectordb";
        vectorDB->saveIndex(vectorDBPath);
        std::cout << "✓ Vector database saved" << std::endl;
        
        // Save file info map and metadata
        std::cout << "Saving file metadata..." << std::endl;
        std::ofstream file(indexPath, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Could not open index file for writing: " + indexPath);
        }
        
        // Write version marker
        uint32_t version = 3;  // CHANGED: Version 3 with page numbers
        file.write(reinterpret_cast<const char*>(&version), sizeof(version));
        
        // Write DB type
        int dbTypeInt = static_cast<int>(dbType);
        file.write(reinterpret_cast<const char*>(&dbTypeInt), sizeof(dbTypeInt));
        
        // Write chunking flag
        file.write(reinterpret_cast<const char*>(&useChunking), sizeof(useChunking));
        
        // Write next file ID
        file.write(reinterpret_cast<const char*>(&nextFileId), sizeof(nextFileId));
        
        // Write number of files
        size_t numFiles = fileInfoMap.size();
        file.write(reinterpret_cast<const char*>(&numFiles), sizeof(numFiles));
        
        for (const auto& pair : fileInfoMap) {
            size_t fileId = pair.first;
            const FileInfo& fileInfo = pair.second;
            
            // Write file ID
            file.write(reinterpret_cast<const char*>(&fileId), sizeof(fileId));
            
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
            
            // Write extracted text (limited)
            std::string limitedText = fileInfo.extractedText;
            if (limitedText.length() > 10000) {
                limitedText = limitedText.substr(0, 10000);
            }
            size_t textLen = limitedText.length();
            file.write(reinterpret_cast<const char*>(&textLen), sizeof(textLen));
            file.write(limitedText.c_str(), textLen);
            
            // ADDED: Write page positions
            size_t numPagePositions = fileInfo.pagePositions.size();
            file.write(reinterpret_cast<const char*>(&numPagePositions), sizeof(numPagePositions));
            for (const auto& pagePos : fileInfo.pagePositions) {
                file.write(reinterpret_cast<const char*>(&pagePos.first), sizeof(pagePos.first));
                file.write(reinterpret_cast<const char*>(&pagePos.second), sizeof(pagePos.second));
            }
            
            // Write chunks
            size_t numChunks = fileInfo.chunks.size();
            file.write(reinterpret_cast<const char*>(&numChunks), sizeof(numChunks));
            
            for (const auto& chunk : fileInfo.chunks) {
                file.write(reinterpret_cast<const char*>(&chunk.chunkIndex), sizeof(chunk.chunkIndex));
                file.write(reinterpret_cast<const char*>(&chunk.startPos), sizeof(chunk.startPos));
                file.write(reinterpret_cast<const char*>(&chunk.endPos), sizeof(chunk.endPos));
                file.write(reinterpret_cast<const char*>(&chunk.vectorId), sizeof(chunk.vectorId));
                
                // ADDED: Write page number information
                file.write(reinterpret_cast<const char*>(&chunk.pageNumber), sizeof(chunk.pageNumber));
                file.write(reinterpret_cast<const char*>(&chunk.startPage), sizeof(chunk.startPage));
                file.write(reinterpret_cast<const char*>(&chunk.endPage), sizeof(chunk.endPage));
                
                size_t chunkTextLen = chunk.chunkText.length();
                file.write(reinterpret_cast<const char*>(&chunkTextLen), sizeof(chunkTextLen));
                file.write(chunk.chunkText.c_str(), chunkTextLen);
            }
            
            // Write legacy vector ID for non-chunked files
            file.write(reinterpret_cast<const char*>(&fileInfo.vectorId), sizeof(fileInfo.vectorId));
        }
        
        // Write vectorToChunkMap
        size_t mapSize = vectorToChunkMap.size();
        file.write(reinterpret_cast<const char*>(&mapSize), sizeof(mapSize));
        
        for (const auto& pair : vectorToChunkMap) {
            file.write(reinterpret_cast<const char*>(&pair.first), sizeof(pair.first));
            file.write(reinterpret_cast<const char*>(&pair.second.first), sizeof(pair.second.first));
            file.write(reinterpret_cast<const char*>(&pair.second.second), sizeof(pair.second.second));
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
    std::ifstream file(indexPath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open index file for reading");
    }
    
    // Read version
    uint32_t version;
    file.read(reinterpret_cast<char*>(&version), sizeof(version));
    
    std::cout << "Loading index version: " << version << std::endl;
    
    if (version < 2 || version > 3) {
        std::cerr << "Warning: Index version mismatch (expected 2 or 3, got " 
                  << version << ")" << std::endl;
    }
    
    // Read DB type
    int dbTypeInt;
    file.read(reinterpret_cast<char*>(&dbTypeInt), sizeof(dbTypeInt));
    DBType loadedDBType = static_cast<DBType>(dbTypeInt);
    
    if (loadedDBType != dbType) {
        std::cerr << "Warning: Loaded DB type differs from initialized DB type" << std::endl;
    }
    
    // Read chunking flag
    file.read(reinterpret_cast<char*>(&useChunking), sizeof(useChunking));
    
    // Read next file ID
    file.read(reinterpret_cast<char*>(&nextFileId), sizeof(nextFileId));
    
    // Read number of files
    size_t numFiles;
    file.read(reinterpret_cast<char*>(&numFiles), sizeof(numFiles));
    
    fileInfoMap.clear();
    
    for (size_t i = 0; i < numFiles; ++i) {
        size_t fileId;
        file.read(reinterpret_cast<char*>(&fileId), sizeof(fileId));
        
        FileInfo fileInfo;
        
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
        
        // ADDED: Read page positions (only for version 3+)
        if (version >= 3) {
            size_t numPagePositions;
            file.read(reinterpret_cast<char*>(&numPagePositions), sizeof(numPagePositions));
            fileInfo.pagePositions.resize(numPagePositions);
            for (size_t j = 0; j < numPagePositions; ++j) {
                file.read(reinterpret_cast<char*>(&fileInfo.pagePositions[j].first), 
                         sizeof(fileInfo.pagePositions[j].first));
                file.read(reinterpret_cast<char*>(&fileInfo.pagePositions[j].second), 
                         sizeof(fileInfo.pagePositions[j].second));
            }
            std::cout << "  Loaded " << numPagePositions << " page positions for " 
                     << fileInfo.filename << std::endl;
        }
        
        // Read chunks
        size_t numChunks;
        file.read(reinterpret_cast<char*>(&numChunks), sizeof(numChunks));
        
        for (size_t j = 0; j < numChunks; ++j) {
            ChunkInfo chunk;
            file.read(reinterpret_cast<char*>(&chunk.chunkIndex), sizeof(chunk.chunkIndex));
            file.read(reinterpret_cast<char*>(&chunk.startPos), sizeof(chunk.startPos));
            file.read(reinterpret_cast<char*>(&chunk.endPos), sizeof(chunk.endPos));
            file.read(reinterpret_cast<char*>(&chunk.vectorId), sizeof(chunk.vectorId));
            
            // ADDED: Read page number information (only for version 3+)
            if (version >= 3) {
                file.read(reinterpret_cast<char*>(&chunk.pageNumber), sizeof(chunk.pageNumber));
                file.read(reinterpret_cast<char*>(&chunk.startPage), sizeof(chunk.startPage));
                file.read(reinterpret_cast<char*>(&chunk.endPage), sizeof(chunk.endPage));
            } else {
                // For older versions, initialize to -1
                chunk.pageNumber = -1;
                chunk.startPage = -1;
                chunk.endPage = -1;
            }
            
            size_t chunkTextLen;
            file.read(reinterpret_cast<char*>(&chunkTextLen), sizeof(chunkTextLen));
            chunk.chunkText.resize(chunkTextLen);
            file.read(&chunk.chunkText[0], chunkTextLen);
            
            fileInfo.chunks.push_back(chunk);
        }
        
        std::cout << "  Loaded " << numChunks << " chunks for " << fileInfo.filename << std::endl;
        
        // Read legacy vector ID
        file.read(reinterpret_cast<char*>(&fileInfo.vectorId), sizeof(fileInfo.vectorId));
        
        fileInfoMap[fileId] = fileInfo;
    }
    
    // Read vectorToChunkMap
    size_t mapSize;
    file.read(reinterpret_cast<char*>(&mapSize), sizeof(mapSize));
    
    vectorToChunkMap.clear();
    for (size_t i = 0; i < mapSize; ++i) {
        size_t vectorId;
        size_t fileId;
        size_t chunkIndex;
        
        file.read(reinterpret_cast<char*>(&vectorId), sizeof(vectorId));
        file.read(reinterpret_cast<char*>(&fileId), sizeof(fileId));
        file.read(reinterpret_cast<char*>(&chunkIndex), sizeof(chunkIndex));
        
        vectorToChunkMap[vectorId] = {fileId, chunkIndex};
    }
    
    file.close();
    
    // Load vector database
    std::string vectorDBPath = indexPath + ".vectordb";
    vectorDB->loadIndex(vectorDBPath);
    
    std::cout << "Index loaded from: " << indexPath << std::endl;
    std::cout << "Loaded " << fileInfoMap.size() << " files" << std::endl;
    std::cout << "Chunking: " << (useChunking ? "enabled" : "disabled") << std::endl;
}

// ============== Utility Functions ==============

double cosineSimilarity(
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