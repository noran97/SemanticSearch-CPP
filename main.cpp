#include "enhanced.h"
#include <iostream>
#include <string>
#include <iomanip>
#include <algorithm>
void printResults(const std::vector<FileInfo>& results, bool showChunks = false) {
    std::cout << "\n========================================" << std::endl;
    std::cout << "Search Results (" << results.size() << " files found)" << std::endl;
    std::cout << "========================================\n" << std::endl;
    
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& file = results[i];
        
        std::cout << "[" << (i + 1) << "] " << file.filename << std::endl;
        std::cout << "    Path: " << file.path << std::endl;
        std::cout << "    Type: " << file.fileType << std::endl;
        std::cout << "    Similarity: " << std::fixed << std::setprecision(4) 
                  << file.similarity << std::endl;
        
        if (!file.chunks.empty()) {
            std::cout << "    Chunks: " << file.chunks.size() << std::endl;
            
            if (showChunks) {
                std::cout << "    Top matching chunks:" << std::endl;
                
                // Sort chunks by similarity
                std::vector<ChunkInfo> sortedChunks = file.chunks;
                std::sort(sortedChunks.begin(), sortedChunks.end(),
                         [](const ChunkInfo& a, const ChunkInfo& b) {
                             return a.similarity > b.similarity;
                         });
                
                // Show top 3 chunks
                for (size_t j = 0; j < std::min(size_t(3), sortedChunks.size()); ++j) {
                    const auto& chunk = sortedChunks[j];
                    std::cout << "      Chunk #" << chunk.chunkIndex 
                              << " (similarity: " << std::fixed << std::setprecision(4)
                              << chunk.similarity << ")" << std::endl;
                    
                    // Show preview (first 100 chars)
                    std::string preview = chunk.chunkText;
                    if (preview.length() > 100) {
                        preview = preview.substr(0, 100) + "...";
                    }
                    std::cout << "      Preview: " << preview << std::endl;
                }
            }
        }
        
        // Show text preview
        std::string preview = file.extractedText;
        if (preview.length() > 200) {
            preview = preview.substr(0, 200) + "...";
        }
        std::cout << "    Preview: " << preview << std::endl;
        std::cout << std::endl;
    }
}

void printUsage(const char* programName) {
    std::cout << "\nUsage:" << std::endl;
    std::cout << "  " << programName << " <command> [options]" << std::endl;
    std::cout << "\nCommands:" << std::endl;
    std::cout << "  index    - Index a directory of documents" << std::endl;
    std::cout << "  search   - Search indexed documents" << std::endl;
    std::cout << "  test     - Test embeddings" << std::endl;
    std::cout << "\nIndex Options:" << std::endl;
    std::cout << "  --dir <path>          Directory to index" << std::endl;
    std::cout << "  --recursive           Recursively index subdirectories" << std::endl;
    std::cout << "  --save <path>         Save index to file" << std::endl;
    std::cout << "  --db <type>           Database type: flat, ivf, hnsw, inmemory (default: flat)" << std::endl;
    std::cout << "  --chunk               Enable text chunking (default: enabled)" << std::endl;
    std::cout << "  --no-chunk            Disable text chunking" << std::endl;
    std::cout << "  --chunk-size <n>      Chunk size in characters (default: 500)" << std::endl;
    std::cout << "  --chunk-overlap <n>   Chunk overlap in characters (default: 50)" << std::endl;
    std::cout << "\nSearch Options:" << std::endl;
    std::cout << "  --load <path>         Load index from file" << std::endl;
    std::cout << "  --query <text>        Search by text query" << std::endl;
    std::cout << "  --file <path>         Search by similar file" << std::endl;
    std::cout << "  --top <n>             Number of results (default: 5)" << std::endl;
    std::cout << "  --show-chunks         Show matching chunks in results" << std::endl;
    std::cout << "\nExample:" << std::endl;
    std::cout << "  # Index with chunking" << std::endl;
    std::cout << "  " << programName << " index --dir ./documents --recursive --save myindex.idx --chunk" << std::endl;
    std::cout << "  # Search with chunk details" << std::endl;
    std::cout << "  " << programName << " search --load myindex.idx --query \"machine learning\" --show-chunks" << std::endl;
    std::cout << std::endl;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        printUsage(argv[0]);
        return 1;
    }
    
    std::string command = argv[1];
    
    // Configuration
    std::string modelPath = "./models/llama-embedding.gguf";
    std::string executablePath = "./llama-embedding";
    std::string directoryPath;
    std::string indexPath;
    std::string queryText;
    std::string queryFile;
    int topK = 5;
    bool recursive = false;
    bool showChunks = false;
    bool useChunking = true;
    size_t chunkSize = 500;
    size_t chunkOverlap = 50;
    DBType dbType = DBType::FAISS_FLAT;
    
    // Parse arguments
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        
        if (arg == "--dir" && i + 1 < argc) {
            directoryPath = argv[++i];
        } else if (arg == "--save" && i + 1 < argc) {
            indexPath = argv[++i];
        } else if (arg == "--load" && i + 1 < argc) {
            indexPath = argv[++i];
        } else if (arg == "--query" && i + 1 < argc) {
            queryText = argv[++i];
        } else if (arg == "--file" && i + 1 < argc) {
            queryFile = argv[++i];
        } else if (arg == "--top" && i + 1 < argc) {
            topK = std::stoi(argv[++i]);
        } else if (arg == "--recursive") {
            recursive = true;
        } else if (arg == "--show-chunks") {
            showChunks = true;
        } else if (arg == "--chunk") {
            useChunking = true;
        } else if (arg == "--no-chunk") {
            useChunking = false;
        } else if (arg == "--chunk-size" && i + 1 < argc) {
            chunkSize = std::stoul(argv[++i]);
        } else if (arg == "--chunk-overlap" && i + 1 < argc) {
            chunkOverlap = std::stoul(argv[++i]);
        } else if (arg == "--db" && i + 1 < argc) {
            std::string dbTypeStr = argv[++i];
            if (dbTypeStr == "flat") {
                dbType = DBType::FAISS_FLAT;
            } else if (dbTypeStr == "ivf") {
                dbType = DBType::FAISS_IVF;
            } else if (dbTypeStr == "hnsw") {
                dbType = DBType::HNSW;
            } else if (dbTypeStr == "inmemory") {
                dbType = DBType::IN_MEMORY;
            } else {
                std::cerr << "Unknown database type: " << dbTypeStr << std::endl;
                return 1;
            }
        } else if (arg == "--model" && i + 1 < argc) {
            modelPath = argv[++i];
        } else if (arg == "--exec" && i + 1 < argc) {
            executablePath = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        }
    }
    
    try {
        if (command == "test") {
            // Test embeddings
            std::cout << "Testing embedding generation..." << std::endl;
            EmbeddingGenerator generator(modelPath, executablePath);
            generator.testEmbeddings();
            return 0;
        }
        else if (command == "index") {
            // Index command
            if (directoryPath.empty()) {
                std::cerr << "Error: --dir is required for indexing" << std::endl;
                printUsage(argv[0]);
                return 1;
            }
            
            std::cout << "\n=== Semantic Document Indexing ===" << std::endl;
            std::cout << "Model: " << modelPath << std::endl;
            std::cout << "Executable: " << executablePath << std::endl;
            std::cout << "Chunking: " << (useChunking ? "enabled" : "disabled") << std::endl;
            if (useChunking) {
                std::cout << "Chunk size: " << chunkSize << std::endl;
                std::cout << "Chunk overlap: " << chunkOverlap << std::endl;
            }
            std::cout << "================================\n" << std::endl;
            
            SemanticSearchEngine engine(modelPath, executablePath, dbType, 
                                       useChunking, chunkSize, chunkOverlap);
            
            engine.indexDirectory(directoryPath, recursive);
            
            if (!indexPath.empty()) {
                engine.saveIndex(indexPath);
            }
            
            std::cout << "\n✓ Indexing completed successfully!" << std::endl;
        }
        else if (command == "search") {
            // Search command
            if (indexPath.empty()) {
                std::cerr << "Error: --load is required for searching" << std::endl;
                printUsage(argv[0]);
                return 1;
            }
            
            if (queryText.empty() && queryFile.empty()) {
                std::cerr << "Error: --query or --file is required for searching" << std::endl;
                printUsage(argv[0]);
                return 1;
            }
            
            std::cout << "\n=== Semantic Document Search ===" << std::endl;
            std::cout << "Loading index from: " << indexPath << std::endl;
            
            SemanticSearchEngine engine(modelPath, executablePath, dbType,
                                       useChunking, chunkSize, chunkOverlap);
            engine.loadIndex(indexPath);
            
            std::cout << "================================\n" << std::endl;
            
            std::vector<FileInfo> results;
            
            if (!queryText.empty()) {
                std::cout << "Query: \"" << queryText << "\"" << std::endl;
                results = engine.searchByText(queryText, topK);
            } else {
                std::cout << "Query file: " << queryFile << std::endl;
                results = engine.searchSimilarFiles(queryFile, topK);
            }
            
            printResults(results, showChunks);
        }
        else {
            std::cerr << "Unknown command: " << command << std::endl;
            printUsage(argv[0]);
            return 1;
        }
        
    } catch (const std::exception& e) {
        std::cerr << "\nError: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}