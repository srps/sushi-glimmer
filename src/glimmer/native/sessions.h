#pragma once
#include <mutex>
#include <set>
#include <string>
#include <utility>

namespace glimmer {
// Named sessions admit one request at a time. A Lease frees its name exactly
// once, when it is reset or destroyed, so every way a request can end
// (finish, cancel, failure, a dropped batch) returns the name.
class Sessions {
public:
  class Lease {
  public:
    Lease() = default;
    Lease(Lease &&other) noexcept
        : owner(std::exchange(other.owner, nullptr)), name(std::move(other.name)) {}
    Lease &operator=(Lease &&other) noexcept {
      if (this != &other) {
        reset();
        owner = std::exchange(other.owner, nullptr);
        name = std::move(other.name);
      }
      return *this;
    }
    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;
    ~Lease() { reset(); }
    void reset() {
      if (auto *o = std::exchange(owner, nullptr))
        o->release(name);
    }

  private:
    friend class Sessions;
    Lease(Sessions *o, std::string n) : owner(o), name(std::move(n)) {}
    Sessions *owner = nullptr;
    std::string name;
  };

  // An empty name needs no lease. Returns false when the name is held.
  bool acquire(const std::string &name, Lease &lease) {
    if (name.empty())
      return true;
    {
      std::lock_guard lock(mutex);
      if (!held.insert(name).second)
        return false;
    }
    // Assigning outside the lock lets a reused lease free its old name.
    lease = Lease(this, name);
    return true;
  }

private:
  void release(const std::string &name) {
    std::lock_guard lock(mutex);
    held.erase(name);
  }
  std::mutex mutex;
  std::set<std::string> held;
};
} // namespace glimmer
