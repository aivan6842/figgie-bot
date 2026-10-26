#pragma once

#include <array>
#include <optional>
#include <vector>

namespace figgie {

// Array indices follow the same suit order used by the browser adapter.
enum class Suit { Spades, Clubs, Diamonds, Hearts };
enum class Side { Bid, Offer };
enum class ActionKind { Quote, Cancel, Take };

struct Quote {
    int seatId;
    int price;
};

struct Market {
    std::optional<Quote> bid;
    std::optional<Quote> offer;
    std::optional<int> lastPrice;
};

struct Self {
    int seatId;
    int cash;
    std::array<int, 4> hand{};
};

struct Trade {
    Suit suit;
    int price;
    std::optional<int> buyer;
    std::optional<int> seller;
    std::optional<double> timeRemainingSeconds;
};

struct MarketState {
    int schemaVersion = 1;
    Self self{};
    std::array<Market, 4> quotes{};
    // Newest first; bounded to the latest 30 trades, not the full round history.
    std::vector<Trade> recentTrades;
    std::optional<double> timeRemainingSeconds;
};

struct Action {
    ActionKind kind;
    Suit suit;
    Side side;  // For Take, the side of the existing quote: Offer buys, Bid sells.
    std::optional<int> price; // Required for Quote and Take; unused for Cancel.
};

// Implement this in your engine. No sockets or lifecycle callbacks required.
std::vector<Action> decide(const MarketState& state);

} // namespace figgie
