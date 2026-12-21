#include "sessions.h"
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using glimmer::Sessions;

static void check(bool ok, const char *what) {
  if (!ok)
    throw std::runtime_error(what);
}

int main() {
  Sessions sessions;
  Sessions::Lease anonymous;
  check(sessions.acquire("", anonymous) && sessions.acquire("", anonymous),
        "unnamed requests never conflict");

  Sessions::Lease first, second;
  check(sessions.acquire("a", first), "free name admitted");
  check(!sessions.acquire("a", second), "held name refused");
  first.reset();
  check(sessions.acquire("a", second), "reset frees the name");

  // A stale owner must not free the name for its next holder.
  first.reset();
  Sessions::Lease moved = std::move(second);
  second.reset();
  Sessions::Lease third;
  check(!sessions.acquire("a", third), "stale or moved-from reset keeps the name held");
  moved.reset();
  check(sessions.acquire("a", third), "moved lease frees the name once");
  third.reset();

  Sessions::Lease reused;
  check(sessions.acquire("p", reused) && sessions.acquire("q", reused),
        "a held lease can take another name");
  check(sessions.acquire("p", third), "reusing a lease frees its old name");
  third.reset();
  reused.reset();

  // The scheduler drops a whole batch when a forward throws, including
  // requests already marked done. Destroying their leases frees every name.
  struct Owner {
    Sessions::Lease lease;
  };
  std::vector<std::unique_ptr<Owner>> active;
  for (auto name : {"x", "y", "z"}) {
    active.push_back(std::make_unique<Owner>());
    check(sessions.acquire(name, active.back()->lease), "batch member admitted");
  }
  active.front()->lease.reset();
  check(sessions.acquire("x", third), "finished member released early");
  third.reset();
  active.clear();
  for (auto name : {"x", "y", "z"}) {
    Sessions::Lease again;
    check(sessions.acquire(name, again), "dropped batch frees its names");
  }
  std::cout << "PASS session leases across reset, move and dropped batches\n";
}
