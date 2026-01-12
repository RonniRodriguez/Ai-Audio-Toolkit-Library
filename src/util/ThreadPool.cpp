/**
 * @file ThreadPool.cpp
 * @brief ThreadPool implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/util/ThreadPool.h"

namespace AudioAI {

ThreadPool::ThreadPool(size_t numThreads) {
    if (numThreads == 0) {
        numThreads = std::thread::hardware_concurrency();
        if (numThreads == 0) numThreads = 4;  // Fallback
    }
    
    for (size_t i = 0; i < numThreads; ++i) {
        m_workers.emplace_back([this] {
            while (true) {
                std::function<void()> task;
                
                {
                    std::unique_lock<std::mutex> lock(m_mutex);
                    m_condition.wait(lock, [this] {
                        return m_stop || !m_tasks.empty();
                    });
                    
                    if (m_stop && m_tasks.empty()) {
                        return;
                    }
                    
                    task = std::move(m_tasks.front());
                    m_tasks.pop();
                    ++m_activeTasks;
                }
                
                task();
                
                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    --m_activeTasks;
                    if (m_tasks.empty() && m_activeTasks == 0) {
                        m_finished.notify_all();
                    }
                }
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = true;
    }
    
    m_condition.notify_all();
    
    for (std::thread& worker : m_workers) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

size_t ThreadPool::pendingTasks() const {
    std::lock_guard<std::mutex> lock(const_cast<std::mutex&>(m_mutex));
    return m_tasks.size();
}

void ThreadPool::waitAll() {
    std::unique_lock<std::mutex> lock(m_mutex);
    m_finished.wait(lock, [this] {
        return m_tasks.empty() && m_activeTasks == 0;
    });
}

} // namespace AudioAI



