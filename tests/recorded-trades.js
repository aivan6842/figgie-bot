// Protocol cases extracted from figgie-1793057113390.json.
// Contains only quotes, actions, confirmations, and the recording owner's state;
// names, credentials, encrypted blobs, and opponents' hands are omitted.
globalThis.recordedTrades = [
  {
    "label": "buy spades at 5",
    "quote": {
      "suit": "spades",
      "type": "offer",
      "seatId": 1,
      "price": 5,
      "tradeId": "0dfe3b9f-7adc-40a0-9049-b0a6841d0131"
    },
    "action": {
      "kind": "take",
      "suit": "spades",
      "side": "offer",
      "price": 5
    },
    "packet": {
      "suit": "spades",
      "price": 5,
      "traderIds": {
        "buyer": 0,
        "seller": 1
      },
      "matchId": "Matchmvpv2nsj",
      "tradeId": "0dfe3b9f-7adc-40a0-9049-b0a6841d0131"
    },
    "confirmation": {
      "suit": "spades",
      "price": 5,
      "traderIds": {
        "buyer": 0,
        "seller": 1
      },
      "tradeId": "0dfe3b9f-7adc-40a0-9049-b0a6841d0131"
    },
    "trade": {
      "type": "trade",
      "suit": "spades",
      "price": 5,
      "buyer": {
        "seatId": 0
      },
      "seller": {
        "seatId": 1
      },
      "timestamp": 232
    },
    "selfBefore": {
      "cash": 280,
      "hand": {
        "spades": 2,
        "clubs": 5,
        "diamonds": 0,
        "hearts": 3
      }
    },
    "selfAfter": {
      "cash": 275,
      "hand": {
        "spades": 3,
        "clubs": 5,
        "diamonds": 0,
        "hearts": 3
      }
    }
  },
  {
    "label": "sell hearts at 10",
    "quote": {
      "suit": "hearts",
      "type": "bid",
      "seatId": 3,
      "price": 10,
      "tradeId": "136727dc-4c3a-4676-a80f-2a7c536dce4a"
    },
    "action": {
      "kind": "take",
      "suit": "hearts",
      "side": "bid",
      "price": 10
    },
    "packet": {
      "suit": "hearts",
      "price": 10,
      "traderIds": {
        "seller": 0,
        "buyer": 3
      },
      "matchId": "Matchmvpv2nsj",
      "tradeId": "136727dc-4c3a-4676-a80f-2a7c536dce4a"
    },
    "confirmation": {
      "suit": "hearts",
      "price": 10,
      "traderIds": {
        "seller": 0,
        "buyer": 3
      },
      "tradeId": "136727dc-4c3a-4676-a80f-2a7c536dce4a"
    },
    "trade": {
      "type": "trade",
      "suit": "hearts",
      "price": 10,
      "buyer": {
        "seatId": 3
      },
      "seller": {
        "seatId": 0
      },
      "timestamp": 230
    },
    "selfBefore": {
      "cash": 275,
      "hand": {
        "spades": 3,
        "clubs": 5,
        "diamonds": 0,
        "hearts": 3
      }
    },
    "selfAfter": {
      "cash": 285,
      "hand": {
        "spades": 3,
        "clubs": 5,
        "diamonds": 0,
        "hearts": 2
      }
    }
  },
  {
    "label": "buy diamonds at 6",
    "quote": {
      "suit": "diamonds",
      "type": "offer",
      "seatId": 2,
      "price": 6,
      "tradeId": "93b67878-f9ae-46be-a5b6-710952859f7e"
    },
    "action": {
      "kind": "take",
      "suit": "diamonds",
      "side": "offer",
      "price": 6
    },
    "packet": {
      "suit": "diamonds",
      "price": 6,
      "traderIds": {
        "buyer": 0,
        "seller": 2
      },
      "matchId": "Matchmvpv2nsj",
      "tradeId": "93b67878-f9ae-46be-a5b6-710952859f7e"
    },
    "confirmation": {
      "suit": "diamonds",
      "price": 6,
      "traderIds": {
        "buyer": 0,
        "seller": 2
      },
      "tradeId": "93b67878-f9ae-46be-a5b6-710952859f7e"
    },
    "trade": {
      "type": "trade",
      "suit": "diamonds",
      "price": 6,
      "buyer": {
        "seatId": 0
      },
      "seller": {
        "seatId": 2
      },
      "timestamp": 228
    },
    "selfBefore": {
      "cash": 285,
      "hand": {
        "spades": 3,
        "clubs": 5,
        "diamonds": 0,
        "hearts": 2
      }
    },
    "selfAfter": {
      "cash": 279,
      "hand": {
        "spades": 3,
        "clubs": 5,
        "diamonds": 1,
        "hearts": 2
      }
    }
  },
  {
    "label": "buy clubs at 4",
    "quote": {
      "suit": "clubs",
      "type": "offer",
      "seatId": 3,
      "price": 4,
      "tradeId": "7030d6b3-4d4c-41ce-bc8e-b9f301a373c8"
    },
    "action": {
      "kind": "take",
      "suit": "clubs",
      "side": "offer",
      "price": 4
    },
    "packet": {
      "suit": "clubs",
      "price": 4,
      "traderIds": {
        "buyer": 0,
        "seller": 3
      },
      "matchId": "Matchmvpv2nsj",
      "tradeId": "7030d6b3-4d4c-41ce-bc8e-b9f301a373c8"
    },
    "confirmation": {
      "suit": "clubs",
      "price": 4,
      "traderIds": {
        "buyer": 0,
        "seller": 3
      },
      "tradeId": "7030d6b3-4d4c-41ce-bc8e-b9f301a373c8"
    },
    "trade": {
      "type": "trade",
      "suit": "clubs",
      "price": 4,
      "buyer": {
        "seatId": 0
      },
      "seller": {
        "seatId": 3
      },
      "timestamp": 227
    },
    "selfBefore": {
      "cash": 279,
      "hand": {
        "spades": 3,
        "clubs": 5,
        "diamonds": 1,
        "hearts": 2
      }
    },
    "selfAfter": {
      "cash": 275,
      "hand": {
        "spades": 3,
        "clubs": 6,
        "diamonds": 1,
        "hearts": 2
      }
    }
  }
];
