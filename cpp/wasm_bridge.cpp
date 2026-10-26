// Translation only: all strategy logic belongs in your implementation of decide().
#include "interface.hpp"
#include <emscripten/bind.h>
#include <stdexcept>
#include <string>

namespace {
using emscripten::val;
constexpr std::array<const char*, 4> suits{"spades", "clubs", "diamonds", "hearts"};
constexpr std::array<const char*, 2> sides{"bid", "offer"};
constexpr std::array<const char*, 3> kinds{"quote", "cancel", "take"};

template <typename T>
std::optional<T> optional(val value) {
    if (value.isNull() || value.isUndefined()) return std::nullopt;
    return value.as<T>();
}

figgie::Suit suitFromString(const std::string& name) {
    for (std::size_t i = 0; i < suits.size(); ++i)
        if (name == suits[i]) return static_cast<figgie::Suit>(i);
    throw std::runtime_error("Unknown suit in market state");
}

std::optional<figgie::Quote> quote(val value) {
    if (value.isNull() || value.isUndefined()) return std::nullopt;
    return figgie::Quote{value["seatId"].as<int>(), value["price"].as<int>()};
}

figgie::MarketState readState(val input) {
    figgie::MarketState state;
    state.schemaVersion = input["schemaVersion"].as<int>();
    if (state.schemaVersion != 1) throw std::runtime_error("Unsupported market state schema");
    const auto self = input["self"];
    state.self.seatId = self["seatId"].as<int>();
    state.self.cash = self["cash"].as<int>();
    for (std::size_t i = 0; i < suits.size(); ++i) {
        state.self.hand[i] = self["hand"][suits[i]].as<int>();
        const auto market = input["quotes"][suits[i]];
        state.quotes[i] = figgie::Market{quote(market["bid"]), quote(market["offer"]),
                                        optional<int>(market["lastPrice"])};
    }
    const auto trades = input["recentTrades"];
    const auto count = trades["length"].as<unsigned>();
    state.recentTrades.reserve(count);
    for (unsigned i = 0; i < count; ++i) {
        const auto trade = trades[i];
        state.recentTrades.push_back({suitFromString(trade["suit"].as<std::string>()),
            trade["price"].as<int>(), optional<int>(trade["buyer"]), optional<int>(trade["seller"]),
            optional<double>(trade["timeRemainingSeconds"])});
    }
    state.timeRemainingSeconds = optional<double>(input["timeRemainingSeconds"]);
    return state;
}

val decideJs(val input) {
    const auto actions = figgie::decide(readState(input));
    auto result = val::array();
    for (const auto& action : actions) {
        auto object = val::object();
        object.set("kind", kinds.at(static_cast<std::size_t>(action.kind)));
        object.set("suit", suits.at(static_cast<std::size_t>(action.suit)));
        object.set("side", sides.at(static_cast<std::size_t>(action.side)));
        if (action.price) object.set("price", *action.price);
        result.call<void>("push", object);
    }
    return result;
}
} // namespace

EMSCRIPTEN_BINDINGS(figgie_adapter) {
    emscripten::function("decide", &decideJs);
}
