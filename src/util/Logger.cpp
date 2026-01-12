/**
 * @file Logger.cpp
 * @brief Logger implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/util/Logger.h"
#include <iostream>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <sstream>

namespace AudioAI {

Logger& Logger::getInstance() {
    static Logger instance;
    return instance;
}

Logger::Logger() = default;
Logger::~Logger() = default;

void Logger::setLevel(LogLevel level) {
    getInstance().m_level = level;
}

LogLevel Logger::getLevel() {
    return getInstance().m_level;
}

void Logger::setCallback(LogCallback callback) {
    std::lock_guard<std::mutex> lock(getInstance().m_mutex);
    getInstance().m_callback = std::move(callback);
}

void Logger::setConsoleOutput(bool enable) {
    std::lock_guard<std::mutex> lock(getInstance().m_mutex);
    getInstance().m_consoleOutput = enable;
}

void Logger::setFileOutput(const std::string& filename) {
    std::lock_guard<std::mutex> lock(getInstance().m_mutex);
    getInstance().m_logFilename = filename;
}

void Logger::log(LogLevel level, const std::string& message, 
                 const char* file, int line) {
    getInstance().logImpl(level, message, file, line);
}

void Logger::trace(const std::string& message, const char* file, int line) {
    log(LogLevel::Trace, message, file, line);
}

void Logger::debug(const std::string& message, const char* file, int line) {
    log(LogLevel::Debug, message, file, line);
}

void Logger::info(const std::string& message, const char* file, int line) {
    log(LogLevel::Info, message, file, line);
}

void Logger::warning(const std::string& message, const char* file, int line) {
    log(LogLevel::Warning, message, file, line);
}

void Logger::error(const std::string& message, const char* file, int line) {
    log(LogLevel::Error, message, file, line);
}

void Logger::fatal(const std::string& message, const char* file, int line) {
    log(LogLevel::Fatal, message, file, line);
}

void Logger::logImpl(LogLevel level, const std::string& message,
                     const char* file, int line) {
    if (level < m_level) return;
    
    std::lock_guard<std::mutex> lock(m_mutex);
    
    // Get timestamp
    auto now = std::chrono::system_clock::now();
    auto time = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;
    
    std::stringstream ss;
    ss << std::put_time(std::localtime(&time), "%Y-%m-%d %H:%M:%S");
    ss << '.' << std::setfill('0') << std::setw(3) << ms.count();
    
    std::string timestamp = ss.str();
    std::string levelStr = logLevelToString(level);
    
    // Format message
    std::stringstream formatted;
    formatted << "[" << timestamp << "] [" << levelStr << "] " << message;
    
    if (file && line > 0) {
        // Extract filename from path
        std::string filepath(file);
        size_t lastSlash = filepath.find_last_of("/\\");
        std::string filename = (lastSlash != std::string::npos) 
            ? filepath.substr(lastSlash + 1) 
            : filepath;
        formatted << " (" << filename << ":" << line << ")";
    }
    
    std::string output = formatted.str();
    
    // Custom callback
    if (m_callback) {
        m_callback(level, message, file, line);
    }
    
    // Console output
    if (m_consoleOutput) {
        if (level >= LogLevel::Error) {
            std::cerr << output << std::endl;
        } else {
            std::cout << output << std::endl;
        }
    }
    
    // File output
    if (!m_logFilename.empty()) {
        std::ofstream logFile(m_logFilename, std::ios::app);
        if (logFile.is_open()) {
            logFile << output << std::endl;
        }
    }
}

} // namespace AudioAI



