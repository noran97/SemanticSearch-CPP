#include "vector_db.h"
#include "enhanced.h"
#include <iostream>
#include <string>
#include <locale>
#include <sstream>
#include <fstream>
#include <regex>
#include <iomanip>
#include <memory>
#include <cstdio>
#include <array>
#include <unistd.h>
#include <signal.h>
#include <sys/wait.h>
#include <chrono>
#include <thread>

class CompleteRAG {
public:
    CompleteRAG(SemanticSearchEngine& engine, 
                const std::string& llamaBinary = "/home/nor/smol_chat/externals/llama.cpp/build/bin/llama-cli",
                const std::string& llamaModel = "")
        : searchEngine(engine), llamaBinary(llamaBinary), llamaModel(llamaModel), 
          useLocalLLM(true), debugMode(false) {
        
        // Check if llama binary exists
        std::ifstream checkBinary(llamaBinary);
        if (!checkBinary.good()) {
            std::cout << "⚠️  Llama binary not found at: " << llamaBinary << std::endl;
            std::cout << "⚠️  Falling back to extraction-only mode" << std::endl;
            useLocalLLM = false;
        } else {
            std::cout << "✓ Llama binary found: " << llamaBinary << std::endl;
        }
        
        // Check if model exists
        if (!llamaModel.empty()) {
            std::ifstream checkModel(llamaModel);
            if (!checkModel.good()) {
                std::cout << "⚠️  Model not found at: " << llamaModel << std::endl;
                std::cout << "⚠️  Falling back to extraction-only mode" << std::endl;
                useLocalLLM = false;
            } else {
                std::cout << "✓ Model loaded: " << llamaModel << std::endl;
            }
        } else if (useLocalLLM) {
            std::cout << "⚠️  No model specified, falling back to extraction-only mode" << std::endl;
            useLocalLLM = false;
        }
    }
    
    ~CompleteRAG() {
        // No cleanup needed for local binary
    }
    
    void setDebug(bool debug) { debugMode = debug; }
    
std::string askQuestion(const std::string& question, int topK = 3, int maxTokens = 800) {
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "RAG Query" << std::endl;
    std::cout << std::string(80, '=') << std::endl;
    std::cout << "Q: " << question << std::endl;
    std::cout << std::string(80, '-') << std::endl;

    std::cout << "\n[1/3] Retrieving documents..." << std::endl;
    auto docs = searchEngine.searchByText(question, topK);

    if (docs.empty()) {
        return "No relevant documents found in the index.";
    }

    std::cout << "Found " << docs.size() << " documents:" << std::endl;
    for (size_t i = 0; i < docs.size(); ++i) {
        std::cout << "[" << (i+1) << "] " << docs[i].filename 
                  << " (similarity: " << std::fixed << std::setprecision(4) 
                  << docs[i].similarity << ")" << std::endl;
        
        if (!docs[i].chunks.empty()) {
            std::vector<ChunkInfo> sortedChunks = docs[i].chunks;
            std::sort(sortedChunks.begin(), sortedChunks.end(),
                     [](const ChunkInfo& a, const ChunkInfo& b) {
                         return a.similarity > b.similarity;
                     });
            
            std::cout << "      ↳ Most relevant chunks:" << std::endl;
            for (size_t j = 0; j < std::min(size_t(3), sortedChunks.size()); ++j) {
                std::string pageInfo = (sortedChunks[j].pageNumber != -1) 
                    ? " (Page " + std::to_string(sortedChunks[j].pageNumber) + ")" : "";
                std::cout << "        • Chunk #" << sortedChunks[j].chunkIndex
                          << pageInfo
                          << " (sim: " << std::fixed << std::setprecision(4)
                          << sortedChunks[j].similarity << ")" << std::endl;
            }
        }
    }
    
    if (debugMode) {
        for (size_t i = 0; i < docs.size(); ++i) {
            std::cout << "\n--- DOCUMENT [" << docs[i].filename << "] ---\n";
            
            if (!docs[i].chunks.empty()) {
                std::vector<ChunkInfo> sortedChunks = docs[i].chunks;
                std::sort(sortedChunks.begin(), sortedChunks.end(),
                         [](const ChunkInfo& a, const ChunkInfo& b) {
                             return a.similarity > b.similarity;
                         });
                
                std::cout << "Top 3 matching chunks:\n";
                for (size_t j = 0; j < std::min(size_t(3), sortedChunks.size()); ++j) {
                    std::string pageInfo = (sortedChunks[j].pageNumber != -1) 
                        ? " [Page " + std::to_string(sortedChunks[j].pageNumber) + "]" : "";
                    std::cout << "  Chunk #" << sortedChunks[j].chunkIndex 
                              << pageInfo
                              << " (sim: " << std::fixed << std::setprecision(4)
                              << sortedChunks[j].similarity << "):\n";
                    std::string preview = sortedChunks[j].chunkText.substr(0, 300);
                    std::cout << "  " << preview << "...\n\n";
                }
            } else {
                std::string preview = docs[i].extractedText.substr(0, 500);
                std::cout << preview << (docs[i].extractedText.length() > 500 ? "..." : "") << "\n";
            }
            
            std::cout << "--- END [" << docs[i].filename << "] ---\n";
        }
    }
    
    std::string answer;
    
    if (useLocalLLM) {
        std::cout << "\n[2/3] Building context from top 3 global chunks..." << std::endl;
        std::string context = buildContext(docs);
        
        std::cout << "[3/3] Generating answer with local Llama..." << std::endl;
        std::string prompt = createPrompt(context, question);
        
        answer = generateWithLocalLlama(prompt, maxTokens);
    } else {
        answer = buildSmartAnswer(docs, question);
    }
    
    // NEW: Collect all chunks globally and sort them
    struct GlobalChunk {
        std::string filename;
        int chunkIndex;
        int pageNumber;
        float similarity;
        std::string chunkText;
    };
    
    std::vector<GlobalChunk> allChunks;
    
    // Collect all chunks with their page numbers
    for (size_t i = 0; i < docs.size(); ++i) {
        if (!docs[i].chunks.empty()) {
            for (const auto& chunk : docs[i].chunks) {
                GlobalChunk gc;
                gc.filename = docs[i].filename;
                gc.chunkIndex = chunk.chunkIndex;
                gc.pageNumber = chunk.pageNumber;  // This should preserve the page number
                gc.similarity = chunk.similarity;
                gc.chunkText = chunk.chunkText;
                allChunks.push_back(gc);
                
                // DEBUG: Print to verify page numbers are being collected
                if (debugMode) {
                    std::cout << "  Collected: " << gc.filename 
                             << " Chunk #" << gc.chunkIndex 
                             << " Page: " << gc.pageNumber 
                             << " Sim: " << gc.similarity << std::endl;
                }
            }
        }
    }
    
    // Sort all chunks globally by similarity
    std::sort(allChunks.begin(), allChunks.end(),
             [](const GlobalChunk& a, const GlobalChunk& b) {
                 return a.similarity > b.similarity;
             });
    
    // Add sources with top 3 global chunks INCLUDING page numbers
    answer += "\n\n" + std::string(80, '-') + "\n";
    answer += "📚 Sources (Top 3 chunks globally):\n";
    
    size_t numChunksToShow = std::min(size_t(3), allChunks.size());
    for (size_t i = 0; i < numChunksToShow; ++i) {
        answer += "  [" + std::to_string(i+1) + "] " + allChunks[i].filename;
        answer += " - Chunk #" + std::to_string(allChunks[i].chunkIndex);
        
        // Add page number if available
        if (allChunks[i].pageNumber != -1) {
            answer += " [Page " + std::to_string(allChunks[i].pageNumber) + "]";
        } else {
            answer += " [Page: N/A]";  // Debug: Show when page is not available
        }
        
        // Format similarity to show 4 decimal places
        std::stringstream simStr;
        simStr << std::fixed << std::setprecision(4) << allChunks[i].similarity;
        answer += " (similarity: " + simStr.str() + ")";
        answer += "\n";
    }
    
    return answer;
}
private:
    SemanticSearchEngine& searchEngine;
    std::string llamaBinary;
    std::string llamaModel;
    bool useLocalLLM;
    bool debugMode;
    
    // Execute command and capture output
    std::string executeCommand(const std::string& command) {
        std::array<char, 128> buffer;
        std::string result;
        
        if (debugMode) {
            std::cout << "\n--- EXECUTING COMMAND ---\n" << command << "\n--- END ---\n";
        }
        
        FILE* pipe = popen(command.c_str(), "r");
        if (!pipe) {
            return "Error: Failed to execute command";
        }
        
        while (fgets(buffer.data(), buffer.size(), pipe) != nullptr) {
            result += buffer.data();
        }
        
        int returnCode = pclose(pipe);
        
        if (debugMode) {
            std::cout << "\n--- COMMAND OUTPUT ---\n" 
                      << result.substr(0, 1000) << "\n--- END ---\n";
            std::cout << "Return code: " << returnCode << std::endl;
        }
        
        if (returnCode != 0) {
            return "Error: Command failed with code " + std::to_string(returnCode);
        }
        
        return result;
    }
    
 
    

std::string generateWithLocalLlama(const std::string& prompt, int maxTokens) {
    // Create a temporary file for the prompt
    std::string tempPromptFile = "/home/nor/smol_chat/rag_prompt" + std::to_string(getpid()) + ".txt";
    
    // Ensure /tmp directory is writable, fallback to current directory
    std::ofstream promptFile(tempPromptFile);
    if (!promptFile.good()) {
        tempPromptFile = "./rag_prompt_" + std::to_string(getpid()) + ".txt";
        promptFile.open(tempPromptFile);
        if (!promptFile.good()) {
            return "Error: Could not create temporary prompt file";
        }
    }
    
    promptFile << prompt;
    promptFile.close();
    
    // Verify file was written
    std::ifstream checkFile(tempPromptFile);
    if (!checkFile.good()) {
        return "Error: Could not write to temporary prompt file";
    }
    checkFile.close();
    
    if (debugMode) {
        std::cout << "  [Debug] Created prompt file: " << tempPromptFile << std::endl;
        std::cout << "  [Debug] Prompt length: " << prompt.length() << " chars" << std::endl;
    }
    
    // Build llama command
    std::stringstream cmd;
    cmd << llamaBinary 
        << " -m " << llamaModel
        << " --file " << tempPromptFile
        << " -n " << maxTokens
        << " --temp 0.5"
        << " --top-k 40"
        << " --top-p 0.95"
        << " --repeat-penalty 1.1"<<" -no-cnv"
        << " --no-display-prompt"  // Don't echo the prompt
        << " 2>&1";  // Capture stderr too
    
    std::string output = executeCommand(cmd.str());
    
    // Clean up temp file
    std::remove(tempPromptFile.c_str());
    
    // Check if the command itself failed
    if (output.find("Error:") == 0) {
        if (debugMode) {
            std::cout << "  [Debug] Command returned error: " << output.substr(0, 200) << std::endl;
        }
        return output;  // Return the error as-is
    }
    
    // Extract the actual response (llama.cpp may add metadata)
    std::string cleaned = cleanLlamaOutput(output);
    
    if (debugMode) {
        std::cout << "  [Debug] Cleaned output length: " << cleaned.length() << " chars" << std::endl;
        std::cout << "  [Debug] First 200 chars: " << cleaned.substr(0, 200) << std::endl;
    }
    
    return cleaned;
}



std::string cleanLlamaOutput(const std::string& output) {
    std::stringstream ss(output);
    std::string line;
    std::stringstream result;
    bool foundResponse = false;
    
    while (std::getline(ss, line)) {
        // Skip common llama.cpp metadata/log lines
        if (line.find("llama_") != std::string::npos ||
            line.find("main:") != std::string::npos ||
            line.find("sampling:") != std::string::npos ||
            line.find("generate:") != std::string::npos ||
            line.find("prompt eval") != std::string::npos ||
            line.find("eval time") != std::string::npos ||
            line.find("load time") != std::string::npos ||
            line.find("sample time") != std::string::npos ||
            line.find("tokens per second") != std::string::npos) {
            continue;
        }
        
        // Skip empty lines at the beginning
        if (!foundResponse && line.empty()) {
            continue;
        }
        
        // Start collecting actual response
        foundResponse = true;
        result << line << "\n";
    }
    
    std::string cleaned = result.str();
    
    // Trim leading and trailing whitespace
    size_t start = cleaned.find_first_not_of(" \t\n\r");
    size_t end = cleaned.find_last_not_of(" \t\n\r");
    
    if (start != std::string::npos && end != std::string::npos) {
        cleaned = cleaned.substr(start, end - start + 1);
    } else {
        cleaned = "";
    }
    
    return cleaned;
}

// Improved isGarbageResponse function:

bool isGarbageResponse(const std::string& text) {
    // Empty or very short responses
    if (text.empty() || text.length() < 20) {
        if (debugMode) std::cout << "  [Garbage Check] Too short: " << text.length() << " chars\n";
        return true;
    }
    
    // Don't treat actual error messages as garbage - let them pass through
    // They'll be handled by the caller
    if (text.find("Error:") == 0 || text.find("error:") == 0) {
        if (debugMode) std::cout << "  [Garbage Check] Error message detected (not garbage)\n";
        return false;  // Changed from true to false
    }
    
    // Count actual words
    std::regex wordRegex("[a-zA-Z]{3,}");
    auto words_begin = std::sregex_iterator(text.begin(), text.end(), wordRegex);
    auto words_end = std::sregex_iterator();
    int wordCount = std::distance(words_begin, words_end);
    
    if (debugMode) {
        std::cout << "  [Garbage Check] Word count: " << wordCount << "\n";
    }
    
    // Too few actual words
    if (wordCount < 10) {
        if (debugMode) std::cout << "  [Garbage Check] Too few words (< 10)\n";
        return true;
    }
    
    // Check for repetitive junk patterns
    std::regex junkPattern("(//|\\\\\\\\|\\*\\*|--|==|\\.\\.\\.|___){5,}");
    if (std::regex_search(text, junkPattern)) {
        if (debugMode) std::cout << "  [Garbage Check] Repetitive pattern found\n";
        return true;
    }
    
    // Check ratio of letters to total characters (should be reasonable for text)
    int letterCount = 0;
    for (char c : text) {
        if (isalpha(c)) letterCount++;
    }
    float letterRatio = static_cast<float>(letterCount) / text.length();
    
    if (letterRatio < 0.4) {  // Less than 40% letters suggests junk
        if (debugMode) std::cout << "  [Garbage Check] Low letter ratio: " << letterRatio << "\n";
        return true;
    }
    
    if (debugMode) std::cout << "  [Garbage Check] Response looks valid\n";
    return false;
}



    
    std::string cleanText(const std::string& text) {
        std::string cleaned;
        cleaned.reserve(text.length());
        
        for (unsigned char c : text) {
            if ((c >= 32 && c <= 126) || c == '\n' || c == '\t' || c >= 128) {
                cleaned += c;
            } else {
                cleaned += ' ';
            }
        }
        
        std::regex multiSpace("  +");
        cleaned = std::regex_replace(cleaned, multiSpace, " ");
        
        std::regex multiNewline("\\n{3,}");
        cleaned = std::regex_replace(cleaned, multiNewline, "\n\n");
        
        return cleaned;
    }
    
    std::string getRelevantText(const FileInfo& doc) {
        if (!doc.chunks.empty()) {
            std::vector<ChunkInfo> sortedChunks = doc.chunks;
            std::sort(sortedChunks.begin(), sortedChunks.end(),
                     [](const ChunkInfo& a, const ChunkInfo& b) {
                         return a.similarity > b.similarity;
                     });
            
            std::stringstream combined;
            size_t maxChunks = std::min(size_t(3), sortedChunks.size());
            
            for (size_t i = 0; i < maxChunks; ++i) {
                if (i > 0) combined << "\n...\n";
                combined << sortedChunks[i].chunkText;
            }
            
            return combined.str();
        } else {
            return doc.extractedText;
        }
    }
    
    std::string extractRelevantParts(const std::string& text, const std::string& question) {
        std::string lowerText = text;
        std::string lowerQuestion = question;
        std::transform(lowerText.begin(), lowerText.end(), lowerText.begin(), ::tolower);
        std::transform(lowerQuestion.begin(), lowerQuestion.end(), lowerQuestion.begin(), ::tolower);
        
        std::regex wordRegex("[a-z]{3,}");
        std::vector<std::string> keywords;
        auto words_begin = std::sregex_iterator(lowerQuestion.begin(), lowerQuestion.end(), wordRegex);
        auto words_end = std::sregex_iterator();
        
        for (std::sregex_iterator i = words_begin; i != words_end; ++i) {
            std::string word = i->str();
            if (word != "the" && word != "and" && word != "for" && word != "are" && 
                word != "that" && word != "this" && word != "with" && word != "what" &&
                word != "how" && word != "when" && word != "where" && word != "who") {
                keywords.push_back(word);
            }
        }
        
        if (keywords.empty()) {
            return text.substr(0, std::min(size_t(1500), text.length()));
        }
        
        std::stringstream result;
        size_t pos = 0;
        
        while (pos < lowerText.length()) {
            size_t bestPos = std::string::npos;
            for (const auto& kw : keywords) {
                size_t found = lowerText.find(kw, pos);
                if (found != std::string::npos && (bestPos == std::string::npos || found < bestPos)) {
                    bestPos = found;
                }
            }
            
            if (bestPos == std::string::npos) break;
            
            size_t start = (bestPos > 200) ? bestPos - 200 : 0;
            size_t length = 400;
            
            if (start + length > text.length()) {
                length = text.length() - start;
            }
            
            result << "..." << text.substr(start, length) << "...\n\n";
            
            pos = bestPos + 100;
            
            if (result.str().length() > 1500) break;
        }
        
        std::string extracted = result.str();
        return extracted.empty() ? text.substr(0, std::min(size_t(1500), text.length())) : extracted;
    }
std::string buildSmartAnswer(const std::vector<FileInfo>& docs, const std::string& question) {
    std::stringstream answer;
    answer << "Based on the most relevant sections:\n\n";
    
    // NEW: Collect all chunks globally with page numbers
    struct GlobalChunk {
        std::string filename;
        int chunkIndex;
        int pageNumber;
        float similarity;
        std::string chunkText;
    };
    
    std::vector<GlobalChunk> allChunks;
    
    for (const auto& doc : docs) {
        if (!doc.chunks.empty()) {
            for (const auto& chunk : doc.chunks) {
                GlobalChunk gc;
                gc.filename = doc.filename;
                gc.chunkIndex = chunk.chunkIndex;
                gc.pageNumber = chunk.pageNumber;
                gc.similarity = chunk.similarity;
                gc.chunkText = chunk.chunkText;
                allChunks.push_back(gc);
            }
        } else {
            // Handle non-chunked documents
            GlobalChunk gc;
            gc.filename = doc.filename;
            gc.chunkIndex = 0;
            gc.pageNumber = -1;
            gc.similarity = doc.similarity;
            gc.chunkText = doc.extractedText;
            allChunks.push_back(gc);
        }
    }
    
    // Sort globally by similarity
    std::sort(allChunks.begin(), allChunks.end(),
             [](const GlobalChunk& a, const GlobalChunk& b) {
                 return a.similarity > b.similarity;
             });
    
    // Show only top 3 chunks globally
    size_t numChunksToShow = std::min(size_t(3), allChunks.size());
    
    for (size_t i = 0; i < numChunksToShow; ++i) {
        answer << "📄 " << allChunks[i].filename 
               << " - Chunk #" << allChunks[i].chunkIndex;
        
        // Add page number
        if (allChunks[i].pageNumber != -1) {
            answer << " [Page " << allChunks[i].pageNumber << "]";
        }
        
        answer << " (similarity: " << std::fixed << std::setprecision(3)
               << allChunks[i].similarity << "):\n\n";
        
        std::string text = cleanText(allChunks[i].chunkText);
        std::string relevant = extractRelevantParts(text, question);
        
        if (relevant.length() > 600) {
            relevant = relevant.substr(0, 600) + "...";
        }
        
        answer << "  " << relevant << "\n\n";
    }
    
    return answer.str();
}
std::string buildContext(const std::vector<FileInfo>& docs) {
    std::stringstream context;
    const int MAX_CHARS = 2500;
    int totalChars = 0;
    
    // NEW: Collect all chunks from all documents with page numbers
    struct GlobalChunk {
        std::string filename;
        int chunkIndex;
        int pageNumber;
        float similarity;
        std::string chunkText;
    };
    
    std::vector<GlobalChunk> allChunks;
    
    for (const auto& doc : docs) {
        if (!doc.chunks.empty()) {
            for (const auto& chunk : doc.chunks) {
                GlobalChunk gc;
                gc.filename = doc.filename;
                gc.chunkIndex = chunk.chunkIndex;
                gc.pageNumber = chunk.pageNumber;  // Preserve page number
                gc.similarity = chunk.similarity;
                gc.chunkText = chunk.chunkText;
                allChunks.push_back(gc);
            }
        } else {
            // For non-chunked documents
            GlobalChunk gc;
            gc.filename = doc.filename;
            gc.chunkIndex = 0;
            gc.pageNumber = -1;
            gc.similarity = doc.similarity;
            gc.chunkText = doc.extractedText;
            allChunks.push_back(gc);
        }
    }
    
    // Sort all chunks globally by similarity (highest first)
    std::sort(allChunks.begin(), allChunks.end(),
             [](const GlobalChunk& a, const GlobalChunk& b) {
                 return a.similarity > b.similarity;
             });
    
    // Take only top 3 chunks globally
    size_t numChunksToUse = std::min(size_t(3), allChunks.size());
    
    for (size_t i = 0; i < numChunksToUse; ++i) {
        std::string text = cleanText(allChunks[i].chunkText);
        
        if (text.length() < 50) continue;
        
        int remainingSpace = MAX_CHARS - totalChars;
        if (remainingSpace <= 0) break;
        
        if (static_cast<int>(text.length()) > remainingSpace) {
            text = text.substr(0, remainingSpace) + "...";
        }
        
        context << "[" << allChunks[i].filename 
                << " - Chunk #" << allChunks[i].chunkIndex;
        
        // Add page number
        if (allChunks[i].pageNumber != -1) {
            context << " (Page " << allChunks[i].pageNumber << ")";
        }
        
        context << " (similarity: " << std::fixed << std::setprecision(3) 
                << allChunks[i].similarity << ")]\n";
        context << text << "\n\n";
        
        totalChars += text.length();
        
        if (totalChars >= MAX_CHARS) break;
    }
    
    return context.str();
}
    
    std::string createPrompt(const std::string& context, const std::string& question) {
    std::stringstream prompt;
    
 
    prompt << "Use the following information to answer the question. You MUST answer in the same language as the question.\n\n";
    prompt << context << "\n";
    prompt << "Question: " << question << "\n";
    prompt << "Answer:";
    
    return prompt.str();
}
};

void printUsage(const char* name) {
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "RAG System - Retrieval-Augmented Generation" << std::endl;
    std::cout << std::string(80, '=') << "\n" << std::endl;
    
    std::cout << "Usage: " << name << " [OPTIONS]\n\n"
              << "Options:\n"
              << "  --index <dir>           Index documents in directory\n"
              << "  --recursive             Index recursively (default: true)\n"
              << "  --no-recursive          Index only top-level directory\n"
              << "  --save-index <file>     Save index to file\n"
              << "  --load-index <file>     Load index from file\n"
              << "  --ask <question>        Ask a question\n"
              << "  --topk <n>              Number of documents to retrieve (default: 3)\n"
              << "  --max-tokens <n>        Max tokens in answer (default: 800)\n"
              << "  --llama-binary <path>   Path to llama-cli binary\n"
              << "  --llama-model <path>    Path to llama model (GGUF)\n"
              << "  --interactive           Interactive Q&A mode\n"
              << "  --db-type <type>        Vector DB: faiss/hnsw/inmemory (default: faiss)\n"
              << "  --chunk                 Enable text chunking (default: enabled)\n"
              << "  --no-chunk              Disable text chunking\n"
              << "  --chunk-size <n>        Chunk size in characters (default: 500)\n"
              << "  --chunk-overlap <n>     Chunk overlap in characters (default: 50)\n"
              << "  --debug                 Show debug information\n"
              << "  --test-embeddings       Test embedding generation\n"
              << "  --help                  Show this help\n\n"
              << "Examples:\n"
              << "  # Index documents with chunking and save\n"
              << "  " << name << " --index ./docs --chunk --save-index my.bin\n\n"
              << "  # Ask a question with local llama\n"
              << "  " << name << " --load-index my.bin \\\n"
              << "    --llama-model /path/to/model.gguf \\\n"
              << "    --ask \"What are the features?\"\n\n"
              << "  # Interactive mode\n"
              << "  " << name << " --load-index my.bin \\\n"
              << "    --llama-model /path/to/model.gguf \\\n"
              << "    --interactive --debug\n\n";
}

int main(int argc, char* argv[]) {
    std::locale::global(std::locale(""));
    std::cout.imbue(std::locale());
    setlocale(LC_ALL, "");
    
    // Default paths
    std::string embModel = "/home/nor/.cache/llama.cpp/ggml-org_embeddinggemma-300M-GGUF_embeddinggemma-300M-Q8_0.gguf";
    std::string llamaEmb = "/home/nor/smol_chat/externals/llama.cpp/build/bin/llama-embedding";
    std::string llamaBinary = "/home/nor/smol_chat/externals/llama.cpp/build/bin/llama-cli";
    std::string llamaModel = "/home/nor/.cache/llama.cpp/google_gemma-3-4b-it-qat-q4_0-gguf_gemma-3-4b-it-q4_0.gguf";  // Must be specified by user
    
    // Command-line arguments
    std::string indexDir, loadIndex, saveIndex, question;
    int topK = 3, maxTokens = 800;
    bool needIndex = false, needAsk = false, interactive = false, recursive = true;
    bool debug = false, testEmbeddings = false;
    bool useChunking = true;
    size_t chunkSize = 500;
    size_t chunkOverlap = 50;
    DBType dbType = DBType::FAISS_FLAT;
    std::string dbTypeStr = "faiss";
    
    // Parse arguments
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        
        if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        }
        else if (arg == "--test-embeddings") {
            testEmbeddings = true;
        }
        else if (arg == "--index" && i+1 < argc) {
            indexDir = argv[++i];
            needIndex = true;
        }
        else if (arg == "--recursive") {
            recursive = true;
        }
        else if (arg == "--no-recursive") {
            recursive = false;
        }
        else if (arg == "--chunk") {
            useChunking = true;
        }
        else if (arg == "--no-chunk") {
            useChunking = false;
        }
        else if (arg == "--chunk-size" && i+1 < argc) {
            chunkSize = std::stoul(argv[++i]);
        }
        else if (arg == "--chunk-overlap" && i+1 < argc) {
            chunkOverlap = std::stoul(argv[++i]);
        }
        else if (arg == "--save-index" && i+1 < argc) {
            saveIndex = argv[++i];
        }
        else if (arg == "--load-index" && i+1 < argc) {
            loadIndex = argv[++i];
        }
        else if (arg == "--ask" && i+1 < argc) {
            question = argv[++i];
            needAsk = true;
        }
        else if (arg == "--topk" && i+1 < argc) {
            topK = std::stoi(argv[++i]);
            if (topK < 1) topK = 1;
            if (topK > 10) topK = 10;
        }
        else if (arg == "--max-tokens" && i+1 < argc) {
            maxTokens = std::stoi(argv[++i]);
            if (maxTokens < 100) maxTokens = 100;
            if (maxTokens > 2000) maxTokens = 2000;
        }
        else if (arg == "--llama-binary" && i+1 < argc) {
            llamaBinary = argv[++i];
        }
        else if (arg == "--llama-model" && i+1 < argc) {
            llamaModel = argv[++i];
        }
        else if (arg == "--interactive" || arg == "-i") {
            interactive = true;
        }
        else if (arg == "--debug" || arg == "-d") {
            debug = true;
        }
        else if (arg == "--db-type" && i+1 < argc) {
            dbTypeStr = argv[++i];
            std::transform(dbTypeStr.begin(), dbTypeStr.end(), dbTypeStr.begin(), ::tolower);
            
            if (dbTypeStr == "faiss") dbType = DBType::FAISS_FLAT;
            else if (dbTypeStr == "hnsw") dbType = DBType::HNSW;
            else if (dbTypeStr == "inmemory") dbType = DBType::IN_MEMORY;
            else {
                std::cerr << "Unknown db-type: " << dbTypeStr << std::endl;
                return 1;
            }
        }
        else {
            std::cerr << "Unknown option: " << arg << std::endl;
            printUsage(argv[0]);
            return 1;
        }
    }
    
    if (!needIndex && !needAsk && !interactive && loadIndex.empty() && !testEmbeddings) {
        printUsage(argv[0]);
        return 1;
    }
    
    try {
        std::cout << "\n" << std::string(80, '=') << std::endl;
        std::cout << "RAG System - Retrieval-Augmented Generation" << std::endl;
        std::cout << std::string(80, '=') << std::endl;
        
        // Initialize engine with chunking support
        SemanticSearchEngine engine(embModel, llamaEmb, dbType, 
                                   useChunking, chunkSize, chunkOverlap);
        
        // Test embeddings if requested
        if (testEmbeddings) {
            std::cout << "\nRunning embedding generation test..." << std::endl;
            EmbeddingGenerator gen(embModel, llamaEmb);
            gen.testEmbeddings();
            std::cout << "\nEmbedding tests completed successfully!" << std::endl;
            return 0;
        }
        
        std::cout << "Embedding Model: " << embModel << std::endl;
        std::cout << "Vector DB:       " << dbTypeStr << std::endl;
        std::cout << "Llama Binary:    " << llamaBinary << std::endl;
        if (!llamaModel.empty()) {
            std::cout << "Llama Model:     " << llamaModel << std::endl;
        }
        std::cout << "Chunking:        " << (useChunking ? "enabled" : "disabled") << std::endl;
        if (useChunking) {
            std::cout << "Chunk Size:      " << chunkSize << " chars" << std::endl;
            std::cout << "Chunk Overlap:   " << chunkOverlap << " chars" << std::endl;
        }
        std::cout << std::string(80, '=') << "\n" << std::endl;
        
        // Load existing index
        if (!loadIndex.empty()) {
            std::cout << "📂 Loading index: " << loadIndex << std::endl;
            engine.loadIndex(loadIndex);
            std::cout << "✓ Index loaded\n" << std::endl;
        }
        
        // Index directory
        if (needIndex && !indexDir.empty()) {
            std::cout << "📑 Indexing directory: " << indexDir << std::endl;
            std::cout << "Recursive: " << (recursive ? "yes" : "no") << std::endl;
            engine.indexDirectory(indexDir, recursive);
            std::cout << "✓ Indexing complete\n" << std::endl;
        }
        
        // Save index
        if (!saveIndex.empty()) {
            std::cout << "💾 Saving index: " << saveIndex << std::endl;
            engine.saveIndex(saveIndex);
            std::cout << "✓ Index saved\n" << std::endl;
        }
        
        // Initialize RAG system
        CompleteRAG rag(engine, llamaBinary, llamaModel);
        rag.setDebug(debug);
        
        // Interactive mode
        if (interactive) {
            std::cout << "\n💬 Interactive Mode\n" << std::endl;
            std::cout << "Commands:\n";
            std::cout << "  Type your question and press Enter\n";
            std::cout << "  'quit', 'exit', or 'q' to exit\n";
            std::cout << std::string(80, '-') << "\n" << std::endl;
            
            while (true) {
                std::cout << "\n❓ Question: ";
                std::string q;
                std::getline(std::cin, q);
                
                if (q.empty()) continue;
                
                std::string qLower = q;
                std::transform(qLower.begin(), qLower.end(), qLower.begin(), ::tolower);
                if (qLower == "quit" || qLower == "exit" || qLower == "q") {
                    std::cout << "\nGoodbye! 👋" << std::endl;
                    break;
                }
                
                std::string answer = rag.askQuestion(q, topK, maxTokens);
                std::cout << "\n" << std::string(80, '=') << std::endl;
                std::cout << "📝 Answer:\n" << std::string(80, '-') << std::endl;
                std::cout << answer << std::endl;
                std::cout << std::string(80, '=') << std::endl;
            }
        }
        // Single question mode
        else if (needAsk) {
            std::string answer = rag.askQuestion(question, topK, maxTokens);
            std::cout << "\n" << std::string(80, '=') << std::endl;
            std::cout << "📝 Answer:\n" << std::string(80, '-') << std::endl;
            std::cout << answer << std::endl;
            std::cout << std::string(80, '=') << std::endl;
        }
        
        std::cout << "\n✅ Done!" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "\n❌ Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}