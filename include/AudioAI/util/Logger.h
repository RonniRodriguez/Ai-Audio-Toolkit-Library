/**
 * @file Logger.h
 * @brief Thread-safe logging utility
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_LOGGER_H
#define AUDIOAI_LOGGER_H

#include "AudioAI/Common.h"
#include <string>
#include <sstream>
#include <mutex>
#include <functional>

namespace AudioAI {

enum class LogLevel {
    Debug,
    Info,
    Warning,
    Error
};

class AUDIOAI_API Logger {
public:
    using LogCallback = std::function<void(LogLevel, const std::string&)>;
    
    static void setLevel(LogLevel level);
    static LogLevel getLevel();
    
    static void setCallback(LogCallback callback);
    static void setOutputFile(const std::string& path);
    static void enableConsole(bool enable);
    
    template<typename... Args>
    static void debug(const char* fmt, Args&&... args) {
        log(LogLevel::Debug, format(fmt, std::forward<Args>(args)...));
    }
    
    template<typename... Args>
    static void info(const char* fmt, Args&&... args) {
        log(LogLevel::Info, format(fmt, std::forward<Args>(args)...));
    }
    
    template<typename... Args>
    static void warning(const char* fmt, Args&&... args) {
        log(LogLevel::Warning, format(fmt, std::forward<Args>(args)...));
    }
    
    template<typename... Args>
    static void error(const char* fmt, Args&&... args) {
        log(LogLevel::Error, format(fmt, std::forward<Args>(args)...));
    }
    
private:
    static void log(LogLevel level, const std::string& message);
    
    template<typename T>
    static void formatArg(std::ostringstream& ss, const T& arg) {
        ss << arg;
    }
    
    static std::string format(const char* fmt) { return std::string(fmt); }
    
    template<typename T, typename... Args>
    static std::string format(const char* fmt, T&& first, Args&&... rest) {
        std::ostringstream ss;
        while (*fmt) {
            if (*fmt == '{' && *(fmt + 1) == '}') {
                formatArg(ss, first);
                return ss.str() + format(fmt + 2, std::forward<Args>(rest)...);
            }
            ss << *fmt++;
        }
        return ss.str();
    }
    
    static LogLevel currentLevel_;
    static LogCallback callback_;
    static std::mutex mutex_;
    static bool consoleEnabled_;
};

} // namespace AudioAI

#endif // AUDIOAI_LOGGER_H
