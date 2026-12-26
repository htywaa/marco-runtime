// 中文：线程与无线程构建共用任务接口，求解器通过同步边界借用调用栈上的数据。
// English: Both builds expose the same job interface. Solver jobs borrow stack data only until the join.

#ifndef MARCO_RUNTIME_MULTITHREADING_THREADPOOL_H
#define MARCO_RUNTIME_MULTITHREADING_THREADPOOL_H

#ifdef THREADS_ENABLE

#include <condition_variable>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace marco::runtime {
class ThreadPool {
public:
  ThreadPool();

  ThreadPool(const ThreadPool &other) = delete;

  ~ThreadPool();

  ThreadPool &operator=(const ThreadPool &other) = delete;

  unsigned int getNumOfThreads() const;

  void async(const std::function<void()> &job);

  void wait();

private:
  void threadLoop();

private:
  unsigned int numOfThreads;

  // Tells the threads to stop looking for jobs.
  bool shouldTerminate = false;

  // Prevents data races to the job queue.
  std::mutex queueMutex;

  // 中文：工作线程在这里等候新任务或终止信号。
  // Allows threads to wait on new jobs or termination.
  std::condition_variable queueCondition;

  // The number of busy threads.
  unsigned int activeThreads;

  // 中文：完成通知覆盖本批全部任务，不能在单个工作线程空闲时提前发送。
  // Signals the completion of all the jobs.
  std::condition_variable completionCondition;

  std::vector<std::thread> threads;
  std::queue<std::function<void()>> jobs;
};
} // namespace marco::runtime

#else

#include <functional>
#include <vector>

namespace marco::runtime {
class ThreadPool {
public:
  unsigned int getNumOfThreads() const;

  void async(const std::function<void()> &job);

  void wait();
};
} // namespace marco::runtime

#endif // THREADS_ENABLE

#include <exception>
#include <mutex>

namespace marco::runtime {
// 中文：求解器回调的同步边界；保留单 worker 的调用线程/TLS。并行任务全部
// 结束后才向拥有恢复责任的调用者传播异常，不改变通用 async 的接口或语义。
// Synchronous solver-callback boundary. Preserve caller TLS with one worker.
// Join every parallel task before rethrowing to the recovery owner; the
// general async interface and its semantics remain unchanged.
template <typename Job>
void runSolverWorkers(ThreadPool &pool, Job &&job) {
  const unsigned count = pool.getNumOfThreads();
  if (count == 1) {
    job(0);
    return;
  }
  std::exception_ptr failure;
  std::mutex failureMutex;
  try {
    for (unsigned worker = 0; worker < count; ++worker) {
      pool.async([&, worker] {
        try {
          job(worker);
        } catch (...) {
          std::lock_guard<std::mutex> lock(failureMutex);
          if (!failure)
            failure = std::current_exception();
        }
      });
    }
  } catch (...) {
    // 中文：入队失败也要等已派发的任务退出，避免引用已离开作用域的异常槽。
    // English: Even if submission fails, join queued jobs before their shared exception slot goes out of scope.
    pool.wait();
    throw;
  }
  pool.wait();
  if (failure)
    std::rethrow_exception(failure);
}
} // namespace marco::runtime

#endif // MARCO_RUNTIME_MULTITHREADING_THREADPOOL_H
