#include "vector_db.h"
#include <iostream>
#include <iomanip>
#include <string>
#include "enhanced.h" // Assumed to contain FileInfo struct and SemanticSearchEngine class

#include <algorithm>
// Note: This function only prints the usage string, it does not perform argument parsing.
void printUsage(const char* programName) {
    std::cout << "Usage: " << programName << " [OPTIONS]\n\n"
              << "Options:\n"
              << "  --index <directory>             Index a directory\n"
              << "  --recursive                     Index recursively (default: true)\n"
              << "  --no-recursive                  Index only top-level directory\n"
              << "  --search <file>                 Search for similar files\n"
              << "  --search-text <text>            Search using text query\n"
              << "  --topk <number>                 Number of results to return (default: 5)\n"
              << "  --save-index <file>             Save index to file\n"
              << "  --load-index <file>             Load index from file\n"
              << "  --model <path>                  Model path (default: ggml-org/embeddinggemma-300M-GGUF)\n"
              << "  --executable <path>             llama-embedding executable path (default: ./llama-embedding)\n"
              << "  --db-type <type>                Vector database type:\n"
              << "                                     inmemory  - Simple in-memory search (default)\n"
              << "                                     faiss     - FAISS Flat index\n"
              << "                                     faiss-ivf - FAISS IVF index (faster for large datasets)\n"
              << "                                     hnsw      - HNSW index (very fast approximate search)\n"
              << "  --help                          Show this help message\n\n"
              << "Examples:\n"
              << "  # Index with FAISS and save\n"
              << "  " << programName << " --db-type faiss --index /path/to/documents --save-index my_index.bin\n\n"
              << "  # Load index and search\n"
              << "  " << programName << " --db-type faiss --load-index my_index.bin --search query.pdf --topk 10\n\n"
              << "  # Search by text\n"
              << "  " << programName;
}

// Assuming FileInfo struct is defined in enhanced.h
void printResults(const std::vector<FileInfo>& results) {
    if (results.empty()) {
        std::cout << "\nNo results found.\n" << std::endl;
        return;
    }
    
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "Search Results (Top " << results.size() << ")" << std::endl;
    std::cout << std::string(80, '=') << std::endl;
    
    for (size_t i = 0; i < results.size(); ++i) {
        std::cout << "\n[" << (i + 1) << "] " << results[i].filename << std::endl;
        std::cout << "    Path:       " << results[i].path << std::endl;
        std::cout << "    Type:       " << results[i].fileType << std::endl;
        std::cout << "    Similarity: " << std::fixed << std::setprecision(4) 
                  << results[i].similarity << std::endl;
        
        // Show text preview (first 200 characters)
        if (!results[i].extractedText.empty()) {
            std::string preview = results[i].extractedText.substr(0, 200);
            // Replace newlines with spaces for cleaner output
            std::replace(preview.begin(), preview.end(), '\n', ' ');
            std::cout << "    Preview:    " << preview;
            if (results[i].extractedText.length() > 200) {
                std::cout << "...";
            }
            std::cout << std::endl;
        }
    }
    
    std::cout << "\n" << std::string(80, '=') << std::endl;
}

int main(int argc, char* argv[]) {
    // Default parameters
    std::string indexDir;
    std::string searchFile;
    std::string searchText; // Assuming this is also a parameter for the engine
    std::string saveIndexPath;
    std::string loadIndexPath;
    std::string modelPath = "/home/nor/.cache/llama.cpp/ggml-org_embeddinggemma-300M-GGUF_embeddinggemma-300M-Q8_0.gguf";
    std::string executablePath = "/home/nor/smol_chat/externals/llama.cpp/build/bin/llama-embedding";
    int topK = 5;
    bool recursive = true;
    bool needIndex = false;
    bool needSearch = false;
    
    DBType dbTypeChoice = DBType::IN_MEMORY; // Default Vector DB type
    std::string dbTypeStr = "inmemory";

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        
        if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        }
        else if (arg == "--index" && i + 1 < argc) {
            indexDir = argv[++i];
            needIndex = true;
        }
        else if (arg == "--recursive") {
            recursive = true;
        }
        else if (arg == "--no-recursive") {
            recursive = false;
        }
        else if (arg == "--search" && i + 1 < argc) {
            searchFile = argv[++i];
            needSearch = true;
        }
        else if (arg == "--search-text" && i + 1 < argc) { // Handle text search
            searchText = argv[++i];
            needSearch = true;
        }
        else if (arg == "--topk" && i + 1 < argc) {
            try {
                topK = std::stoi(argv[++i]);
            } catch (const std::exception& e) {
                std::cerr << "Error: --topk requires an integer value." << std::endl;
                return 1;
            }
        }
        else if (arg == "--save-index" && i + 1 < argc) {
            saveIndexPath = argv[++i];
        }
        else if (arg == "--load-index" && i + 1 < argc) {
            loadIndexPath = argv[++i];
        }
        else if (arg == "--model" && i + 1 < argc) {
            modelPath = argv[++i];
        }
        else if (arg == "--executable" && i + 1 < argc) {
            executablePath = argv[++i];
        }
        else if (arg == "--db-type" && i + 1 < argc) { // <--- THIS WAS MISSING
            dbTypeStr = argv[++i];
            if (dbTypeStr == "inmemory") {
                dbTypeChoice = DBType::IN_MEMORY;
            } else if (dbTypeStr == "faiss") {
                dbTypeChoice = DBType::FAISS_FLAT;
            } else if (dbTypeStr == "faiss-ivf") {
                dbTypeChoice = DBType::FAISS_IVF;
            } else if (dbTypeStr == "hnsw") {
                dbTypeChoice = DBType::HNSW;
            } else {
                std::cerr << "Error: Unknown DB type '" << dbTypeStr << "'." << std::endl;
                printUsage(argv[0]);
                return 1;
            }
        }
        else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            printUsage(argv[0]);
            return 1;
        }
    }
    
    // Validate arguments
    if (!needIndex && !needSearch && loadIndexPath.empty()) {
        std::cerr << "Error: Must specify --index, --search, --search-text, or --load-index\n" << std::endl;
        printUsage(argv[0]);
        return 1;
    }
    
    if (needSearch && searchFile.empty() && searchText.empty()) {
         std::cerr << "Error: --search requires a file path or --search-text requires text input.\n" << std::endl;
         return 1;
    }
    
    try {
        std::cout << "\n" << std::string(80, '=') << std::endl;
        std::cout << "Semantic Search Engine" << std::endl;
        std::cout << std::string(80, '=') << std::endl;
        std::cout << "Model:      " << modelPath << std::endl;
        std::cout << "Executable: " << executablePath << std::endl;
        std::cout << "DB Type:    " << dbTypeStr << std::endl; // Output the parsed type
        std::cout << std::string(80, '=') << "\n" << std::endl;
        
        // Initialize search engine with the parsed DBType
        SemanticSearchEngine engine(modelPath, executablePath, dbTypeChoice);
        
        // Load existing index if specified
        if (!loadIndexPath.empty()) {
            std::cout << "Loading index from: " << loadIndexPath << std::endl;
            engine.loadIndex(loadIndexPath);
            std::cout << std::endl;
        }
        
        // Index directory if specified
        if (needIndex && !indexDir.empty()) {
            std::cout << "Indexing directory: " << indexDir << std::endl;
            std::cout << "Recursive: " << (recursive ? "Yes" : "No") << std::endl;
            std::cout << std::endl;
            
            engine.indexDirectory(indexDir, recursive);
            
            std::cout << "\nIndexing completed!" << std::endl;
        }
        
        // Save index if specified
        if (!saveIndexPath.empty()) {
            std::cout << "\nSaving index to: " << saveIndexPath << std::endl;
            engine.saveIndex(saveIndexPath);
            std::cout << std::endl;
        }
        
        // Perform search if specified
        if (needSearch) {
            if (!searchFile.empty()) {
                std::cout << "\nSearching for files similar to file: " << searchFile << std::endl;
                auto results = engine.searchSimilarFiles(searchFile, topK);
                printResults(results);
            } else if (!searchText.empty()) {
                std::cout << "\nSearching for files similar to text query: \"" << searchText << "\"" << std::endl;
               
        }}
        
        std::cout << "\nDone!" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "\nError: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
