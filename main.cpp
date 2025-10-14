#include "cv_search.h"
#include <iostream>
#include <iomanip>
#include <limits>
#include <filesystem>
using namespace std::filesystem;
namespace fs = std::filesystem;
void printSearchResults(const std::vector<CVSearchEngine::CVResult>& results) {
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "SEARCH RESULTS - Top " << results.size() << " Candidates" << std::endl;
    std::cout << std::string(80, '=') << std::endl;
    
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& result = results[i];
        
        std::cout << "\n#" << (i + 1) << " - " << result.fileInfo.filename << std::endl;
        std::cout << std::string(80, '-') << std::endl;
        
        std::cout << "Overall Match: " << std::fixed << std::setprecision(1) 
                  << (result.overallScore * 100) << "%" << std::endl;
        
        std::cout << "  └─ Semantic: " << (result.semanticScore * 100) << "%"
                  << " | Skills: " << (result.skillMatchScore * 100) << "%"
                  << " | Experience: " << result.profile.yearsOfExperience << " years"
                  << std::endl;
        
        // Display matched skills
        std::cout << "\nSkills Found: ";
        if (result.profile.skills.empty()) {
            std::cout << "None detected";
        } else {
            for (size_t j = 0; j < std::min(result.profile.skills.size(), size_t(5)); ++j) {
                std::cout << result.profile.skills[j];
                if (j < std::min(result.profile.skills.size(), size_t(5)) - 1) {
                    std::cout << ", ";
                }
            }
            if (result.profile.skills.size() > 5) {
                std::cout << " +" << (result.profile.skills.size() - 5) << " more";
            }
        }
        std::cout << std::endl;
        
        // Display contact info if available
        if (!result.profile.email.empty() || !result.profile.phone.empty()) {
            std::cout << "\nContact: ";
            if (!result.profile.email.empty()) {
                std::cout << result.profile.email;
            }
            if (!result.profile.phone.empty()) {
                if (!result.profile.email.empty()) std::cout << " | ";
                std::cout << result.profile.phone;
            }
            std::cout << std::endl;
        }
        
        std::cout << "\nFile Location: " << result.fileInfo.path << std::endl;
    }
    
    std::cout << "\n" << std::string(80, '=') << std::endl;
}

void searchAIEngineer(CVSearchEngine& engine) {
    CVSearchEngine::SearchCriteria criteria;
    criteria.jobDescription = "AI Engineer with strong machine learning and deep learning skills. "
                              "Experience with Python, TensorFlow, PyTorch. "
                              "Computer vision and NLP background preferred.";
    
    criteria.requiredSkills = {"python", "machine learning", "deep learning", 
                               "tensorflow", "pytorch"};
    criteria.preferredSkills = {"computer vision", "nlp", "opencv", "transformers"};
    criteria.minYearsExperience = 3;
    criteria.maxYearsExperience = 10;
    
    std::cout << "\n🔍 Searching for AI Engineers with 3-10 years experience..." << std::endl;
    auto results = engine.searchCVs(criteria, 5);
    printSearchResults(results);
}

void searchSoftwareDeveloper(CVSearchEngine& engine) {
    CVSearchEngine::SearchCriteria criteria;
    criteria.jobDescription = "Software Developer with full-stack experience. "
                              "Proficient in modern web technologies, databases, and cloud platforms. "
                              "Experience with agile development methodologies.";
    
    criteria.requiredSkills = {"python", "javascript", "react", "node.js", "sql"};
    criteria.preferredSkills = {"aws", "docker", "kubernetes", "agile"};
    criteria.minYearsExperience = 2;
    criteria.maxYearsExperience = 8;
    
    std::cout << "\n🔍 Searching for Software Developers with 2-8 years experience..." << std::endl;
    auto results = engine.searchCVs(criteria, 5);
    printSearchResults(results);
}

void searchDataScientist(CVSearchEngine& engine) {
    CVSearchEngine::SearchCriteria criteria;
    criteria.jobDescription = "Data Scientist with expertise in statistical analysis, "
                              "machine learning, and data visualization. "
                              "Strong programming skills in Python and R.";
    
    criteria.requiredSkills = {"python", "machine learning", "statistics", 
                               "data analysis", "pandas"};
    criteria.preferredSkills = {"r", "tableau", "sql", "spark", "scikit-learn"};
    criteria.minYearsExperience = 2;
    criteria.maxYearsExperience = 10;
    criteria.education = "master";
    
    std::cout << "\n🔍 Searching for Data Scientists with Master's degree and 2-10 years..." << std::endl;
    auto results = engine.searchCVs(criteria, 5);
    printSearchResults(results);
}

void customSearch(CVSearchEngine& engine) {
    std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    
    CVSearchEngine::SearchCriteria criteria;
    
    std::cout << "\n=== Custom Search ===" << std::endl;
    
    // Get job description
    std::cout << "\nEnter job description (or job title): ";
    std::getline(std::cin, criteria.jobDescription);
    
    // Get required skills
    std::cout << "\nEnter required skills (comma-separated): ";
    std::string skillsInput;
    std::getline(std::cin, skillsInput);
    
    std::istringstream skillsStream(skillsInput);
    std::string skill;
    while (std::getline(skillsStream, skill, ',')) {
        // Trim whitespace
        skill.erase(0, skill.find_first_not_of(" \t"));
        skill.erase(skill.find_last_not_of(" \t") + 1);
        if (!skill.empty()) {
            criteria.requiredSkills.push_back(skill);
        }
    }
    
    // Get preferred skills
    std::cout << "Enter preferred skills (comma-separated, optional): ";
    std::string prefSkillsInput;
    std::getline(std::cin, prefSkillsInput);
    
    std::istringstream prefSkillsStream(prefSkillsInput);
    while (std::getline(prefSkillsStream, skill, ',')) {
        skill.erase(0, skill.find_first_not_of(" \t"));
        skill.erase(skill.find_last_not_of(" \t") + 1);
        if (!skill.empty()) {
            criteria.preferredSkills.push_back(skill);
        }
    }
    
    // Get experience range
    std::cout << "Minimum years of experience: ";
    std::cin >> criteria.minYearsExperience;
    
    std::cout << "Maximum years of experience: ";
    std::cin >> criteria.maxYearsExperience;
    
    // Get education requirement
    std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    std::cout << "Required education (bachelor/master/phd, or leave empty): ";
    std::getline(std::cin, criteria.education);
    
    // Get number of results
    std::cout << "Number of top results to show: ";
    int topK;
    std::cin >> topK;
    
    std::cout << "\n🔍 Searching..." << std::endl;
    auto results = engine.searchCVs(criteria, topK);
    printSearchResults(results);
}

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cout << "Usage: " << argv[0] 
                  << " <cv_directory> <model_path> <llama_executable>" << std::endl;
        std::cout << "\nExample:" << std::endl;
        std::cout << "  " << argv[0] << " ./cvs ./model.gguf ./llama-embedding" << std::endl;
        return 1;
    }
    
    std::string cvDirectory = argv[1];
    std::string modelPath = argv[2];
    std::string llamaExec = argv[3];
    
    std::cout << "\n╔════════════════════════════════════════╗" << std::endl;
    std::cout << "║   CV Semantic Search Engine for HR    ║" << std::endl;
    std::cout << "╚════════════════════════════════════════╝\n" << std::endl;
    
    // Initialize search engine
    // Use FAISS_FLAT for small datasets (<100 CVs)
    // Use FAISS_IVF for large datasets (>1000 CVs)
    CVSearchEngine engine(modelPath, llamaExec, DBType::FAISS_FLAT);
    
    // Check if index already exists
    std::string indexPath = "cv_index.bin";
    if (fs::exists(indexPath)) {
        std::cout << "Loading existing index..." << std::endl;
        try {
            engine.loadCVIndex(indexPath);
            std::cout << "✓ Index loaded successfully!\n" << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "Error loading index: " << e.what() << std::endl;
            std::cout << "Creating new index...\n" << std::endl;
            engine.indexDirectory(cvDirectory, true);
            engine.saveCVIndex(indexPath);
        }
    } else {
        std::cout << "Creating new index from: " << cvDirectory << "\n" << std::endl;
        engine.indexDirectory(cvDirectory, true);
        std::cout << "\nSaving index..." << std::endl;
        engine.saveCVIndex(indexPath);
        std::cout << "✓ Index saved to: " << indexPath << "\n" << std::endl;
    }
    
    // Interactive search loop
    while (true) {
        std::cout << "\n" << std::string(80, '=') << std::endl;
        std::cout << "SEARCH MENU" << std::endl;
        std::cout << std::string(80, '=') << std::endl;
        std::cout << "1. Search for AI/ML Engineer" << std::endl;
        std::cout << "2. Search for Software Developer" << std::endl;
        std::cout << "3. Search for Data Scientist" << std::endl;
        std::cout << "4. Custom Search" << std::endl;
        std::cout << "5. Reindex CVs" << std::endl;
        std::cout << "6. Exit" << std::endl;
        std::cout << "\nChoice: ";
        
        int choice;
        std::cin >> choice;
        
        if (std::cin.fail()) {
            std::cin.clear();
            std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
            std::cout << "Invalid input. Please enter a number." << std::endl;
            continue;
        }
        
        switch (choice) {
            case 1:
                searchAIEngineer(engine);
                break;
            case 2:
                searchSoftwareDeveloper(engine);
                break;
            case 3:
                searchDataScientist(engine);
                break;
            case 4:
                customSearch(engine);
                break;
            case 5:
                std::cout << "\nReindexing CVs from: " << cvDirectory << std::endl;
                engine.indexDirectory(cvDirectory, true);
                std::cout << "\nSaving updated index..." << std::endl;
                engine.saveCVIndex(indexPath);
                std::cout << "✓ Index updated successfully!\n" << std::endl;
                break;
            case 6:
                std::cout << "\nThank you for using CV Search Engine. Goodbye!" << std::endl;
                return 0;
            default:
                std::cout << "Invalid choice. Please select 1-6." << std::endl;
        }
    }
    
    return 0;
}