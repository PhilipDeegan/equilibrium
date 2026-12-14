#ifndef EQUILIBRIUM_CORE_DEF_PHLOP_HPP
#define EQUILIBRIUM_CORE_DEF_PHLOP_HPP

#if __has_include("damn/core/def/phlop.hpp")
#include "damn/core/def/phlop.hpp"  // IWYU pragma: keep
#endif

#if !defined(_PHLOP_TIMER_EXPORTED_) and                               \
    __has_include("phlop/timing/mpi_scope_timer.hpp") and              \
    (!defined(EQUILIBRIUM_HAVE_PHLOP) || EQUILIBRIUM_HAVE_PHLOP == 1)
#if __has_include("mpi.h")
#if __has_include("phlop/timing/mpi_para_scope_timer.hpp")
#include "phlop/timing/mpi_para_scope_timer.hpp"  // IWYU pragma: keep
#else
#include "phlop/timing/mpi_scope_timer.hpp"  // IWYU pragma: keep
#endif
#else
#include "phlop/timing/scope_timer.hpp"  // IWYU pragma: keep
#endif
#endif

#if defined(_PHLOP_TIMER_EXPORTED_) and \
    (!defined(EQUILIBRIUM_HAVE_PHLOP) || EQUILIBRIUM_HAVE_PHLOP == 1)

#if _PHLOP_TIMER_EXPORTED_ == 3
#define EQUILIBRIUM_PHLOP_TIMER phlop::mpi::para
#elif _PHLOP_TIMER_EXPORTED_ == 2
#define EQUILIBRIUM_PHLOP_TIMER phlop::mpi
#elif _PHLOP_TIMER_EXPORTED_ == 1
#define EQUILIBRIUM_PHLOP_TIMER phlop::para
#else
#define EQUILIBRIUM_PHLOP_TIMER phlop
#endif

#define EQUILIBRIUM_HAVE_PHLOP 1
#define EQUILIBRIUM_WITH_PHLOP(...) __VA_ARGS__
#define EQUILIBRIUM_WITHOUT_PHLOP(...)
#define EQ_SCOPE_TIMER PHLOP_SCOPE_TIMER
#define EQ_SCOPE PHLOP_SCOPE

#else

#define EQUILIBRIUM_HAVE_PHLOP 0
#define EQUILIBRIUM_WITH_PHLOP(...)
#define EQUILIBRIUM_WITHOUT_PHLOP(...) __VA_ARGS__
#define EQ_SCOPE_TIMER(...)
#define EQ_SCOPE(...)

#endif

#endif /* EQUILIBRIUM_CORE_DEF_PHLOP_HPP */
