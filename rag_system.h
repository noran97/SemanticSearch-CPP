#ifndef RAG_SYSTEM_H
#define RAG_SYSTEM_H

#include <string>
#include <vector>
#include "enhanced.h"

/**
 * RAGSystem - Retrieval-Augmented Generation System
 * Combines semantic search with LLM-based answer generation
 */
class RAGSystem {
public:
    /**
     * Constructor
     * @param searchEngine Reference to initialized SemanticSearchEngine
     * @param llmModelPath Path to the LLM model (.gguf file)
     * @param llmExecutable Path to llama-cli executable
     */
    RAGSystem(SemanticSearchEngine& searchEngine,
              const std::string& llmModelPath,
              const std::string& llmExecutable);
    
    /**
     * Ask a question and get an answer based on retrieved documents
     * @param question User's question
     * @param topK Number of documents to retrieve (default: 3)
     * @param maxTokens Maximum tokens for LLM response (default: 512)
     * @return Generated answer
     */
    std::string askQuestion(const std::string& question, 
                           int topK = 3, 
                           int maxTokens = 512);
    
    /**
     * Get the last retrieved documents for transparency
     */
    std::vector<FileInfo> getLastRetrievedDocs() const { return lastRetrievedDocs; }
    
    /**
     * Set system prompt for the LLM
     */
    void setSystemPrompt(const std::string& prompt) { systemPrompt = prompt; }
    
    /**
     * Enable/disable citation mode (includes document sources in answer)
     */
    void setCitationMode(bool enable) { citationMode = enable; }
    
private:
    SemanticSearchEngine& searchEngine;
    std::string llmModelPath;
    std::string llmExecutable;
    std::string systemPrompt;
    bool citationMode;
    std::vector<FileInfo> lastRetrievedDocs;
        std::string tryLLMGeneration(const std::string& promptFile, 
                                int maxTokens, 
                                const std::string& extraFlag = "");
    std::string tryLLMGenerationWithPromptArg(const std::string& prompt, 
                                             int maxTokens);
    /**
     * Generate response using LLM
     */
    std::string generateResponse(const std::string& prompt, int maxTokens);
    
    /**
     * Build context from retrieved documents
     */
    std::string buildContext(const std::vector<FileInfo>& docs);
    
    /**
     * Create the full prompt with context and question
     */
    std::string createPrompt(const std::string& context, const std::string& question);
    
    /**
     * Clean and format the LLM output
     */
    std::string cleanOutput(const std::string& rawOutput);
    
    /**
     * Escape text for shell commands
     */
    std::string escapeForShell(const std::string& text);
};

#endif // RAG_SYSTEM_H