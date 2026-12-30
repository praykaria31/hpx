//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/algorithm.hpp>
#include <hpx/functional.hpp>

#if defined(HPX_HAVE_DATAPAR)
#include <hpx/datapar.hpp>
#endif

#include <functional>
#include <type_traits>
#include <vector>

#include "loops.hpp"

namespace single_loop {

    template <bool Coin>
    using copy_if_comparison =
        std::conditional_t<Coin, std::equal_to<>, std::greater_equal<>>;

    template <bool Coin>
    auto copy_if_bound()
    {
        return hpx::bind_back(copy_if_comparison<Coin>{}, Coin ? 1.0 : 0.0);
    }

    template <bool Coin>
    struct scalar_copy_if_predicate
    {
        bool operator()(double value) const
        {
            return copy_if_comparison<Coin>{}(value, Coin ? 1.0 : 0.0);
        }
    };
}    // namespace single_loop

// Share the bound comparison's cost model without exposing it to datapar.
template <bool Coin>
struct hpx::traits::is_memory_bound_builtin_operation<
    single_loop::scalar_copy_if_predicate<Coin>> : std::true_type
{
};

template <bool Coin, typename... Args>
struct hpx::traits::get_task_timing_for<
    single_loop::scalar_copy_if_predicate<Coin>, Args...>
{
    static hpx::threads::task_size_and_time call(
        single_loop::scalar_copy_if_predicate<Coin> const&) noexcept
    {
        auto bound = single_loop::copy_if_bound<Coin>();
        return hpx::traits::get_task_timing_for<decltype(bound), Args...>::call(
            bound);
    }
};

namespace single_loop {

    namespace {

        template <bool Coin, bool AutoSimd>
        loop copy_if_case(std::string_view name)
        {
            return make_loop(name,
                {.reads = Coin ? input::coin : input::random},
                [](auto const& policy, data& d) {
                    auto& values = Coin ? d.coin : d.a;
                    auto const pred = [] {
                        if constexpr (AutoSimd)
                            return copy_if_bound<Coin>();
                        else
                            return scalar_copy_if_predicate<Coin>{};
                    }();
#if defined(HPX_HAVE_DATAPAR)
                    static_assert(
                        hpx::parallel::detail::datapar_copy_if_auto_applies<
                            std::decay_t<decltype(policy)>,
                            decltype(values.begin()), decltype(pred),
                            hpx::identity>() == AutoSimd);
#endif
                    hpx::copy_if(policy, values.begin(), values.end(),
                        d.c.begin(), pred);
                });
        }

        template <bool Coin>
        void add_copy_if_cases(std::vector<loop>& loops)
        {
            loops.push_back(copy_if_case<Coin, false>(
                Coin ? "copy_if_coin_scalar" : "copy_if_scalar"));
#if defined(HPX_HAVE_DATAPAR)
            if constexpr (hpx::parallel::detail::datapar_copy_if_auto_applies<
                              hpx::execution::parallel_policy,
                              std::vector<double>::iterator,
                              decltype(copy_if_bound<Coin>()), hpx::identity>())
            {
                loops.push_back(copy_if_case<Coin, true>(
                    Coin ? "copy_if_coin_auto_simd" : "copy_if_auto_simd"));
            }
#endif
        }
    }    // namespace

    std::vector<loop> copy_if_loops()
    {
        std::vector<loop> loops{
            make_loop("copy_if", {},
                [](auto const& policy, data& d) {
                    hpx::copy_if(policy, d.a.begin(), d.a.end(), d.c.begin(),
                        hpx::bind_back(std::greater_equal<>(), 0.0));
                }),
            make_loop("copy_if_coin", {.reads = input::coin},
                [](auto const& policy, data& d) {
                    hpx::copy_if(policy, d.coin.begin(), d.coin.end(),
                        d.c.begin(), hpx::bind_back(std::equal_to<>(), 1.0));
                })};
        add_copy_if_cases<false>(loops);
        add_copy_if_cases<true>(loops);
        return loops;
    }
}    // namespace single_loop
