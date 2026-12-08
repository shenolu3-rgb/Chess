// Compile as a separate test executable; the engine remains a single-file program.
#define main chess_engine_main
#include "../chess_engine_nnue512.cpp"
#undef main
#include <cassert>

static void resetSearch() {
    for (auto& e : TT) e = TTEntry();
    memset(history, 0, sizeof(history));
    memset(contHist, 0, sizeof(contHist));
    memset(contHist2, 0, sizeof(contHist2));
    memset(corrHist, 0, sizeof(corrHist));
    memset(capHist, 0, sizeof(capHist));
    for (auto& m : excludedMove) m = NO_MOVE;
    for (auto& m : moveStack) m = NO_MOVE;
    stopFlag = false; ponderFlag = false; nodeCount = 0; nodeLimit = 0;
    repetitionFloor = 0; rootHistorySize = 0; restrictRootMoves = false; bypassBook = false; rootSearchMoves.clear();
    timeLimitMs = hardLimitMs = 10000000;
    searchStartTimeMs = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now().time_since_epoch()).count();
}
static Board fen(const char* text) { Board b{}; assert(parseFen(b, text)); return b; }
static void move(Board& b, const string& text) {
    vector<Move> legal; generateLegalMoves(b, legal);
    Move m = NO_MOVE; assert(parseUserMove(b, legal, text, m));
    Undo u; makeMove(b, m, u);
    assert(b.hash == computeHash(b));
    assert(NNUE::accumulatorsMatch(b));
    positionHistory.push_back(b.hash);
}
int main() {
    initTables(); initZobrist();
    string err; assert(NNUE::load("nnue_512.bin", err));
    Board b{};
    assert(!parseFen(b, "8/8/8/8/8/8/8/8 w - - 0 1"));
    assert(!parseFen(b, "8/8/8/8/8/8/8/999999K w - - 0 1"));
    assert(!parseFen(b, "4k3/8/8/8/8/8/8/4K3 w K - 0 1"));

    Board a = fen("k7/8/8/4KPp1/8/8/8/8 w - g6 0 1");
    b = fen("k7/8/8/4KPp1/8/8/8/8 w - - 0 1");
    assert(hasLegalEnPassant(a) && a.hash != b.hash);
    {
        vector<Move> legal; generateLegalMoves(a, legal); Move ep = NO_MOVE;
        assert(parseUserMove(a, legal, "f5g6", ep) && ep.flag == EP_CAPTURE);
        uint64_t before = a.hash; int full = a.fullmoveNumber;
        Undo u; makeMove(a, ep, u); assert(a.hash == computeHash(a));
        unmakeMove(a, ep, u); assert(a.hash == before && a.fullmoveNumber == full);
        assert(NNUE::accumulatorsMatch(a));
    }
    a = fen("k7/8/8/4KPpr/8/8/8/8 w - g6 0 1");
    b = fen("k7/8/8/4KPpr/8/8/8/8 w - - 0 1");
    assert(!hasLegalEnPassant(a) && a.hash == b.hash);
    a = fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1");
    b = fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
    assert(a.hash == b.hash);
    positionHistory.clear(); setupStartPosition(a); positionHistory.push_back(a.hash);
    for (auto m : {"e2e4", "g8f6", "g1f3", "f6g8", "f3g1", "g8f6", "g1f3", "f6g8", "f3g1"}) move(a, m);
    int count = 0; for (auto h : positionHistory) if (h == a.hash) ++count;
    assert(count == 3 && a.fullmoveNumber == 5);
    a = fen("7k/8/8/8/8/8/8/KQ6 w - - 0 1");
    b = fen("7k/8/8/8/8/8/8/KQ6 w - - 99 1");
    assert(a.hash == b.hash && ttKey(a) != ttKey(b));
    // A second occurrence from game history is not yet a threefold draw.
    a.halfmoveClock = 10;
    positionHistory = {a.hash, 1, 2, a.hash}; rootHistorySize = 3;
    assert(!isRepetition(a));
    positionHistory = {a.hash, 1, a.hash, 2, 3, a.hash}; rootHistorySize = 5;
    assert(isRepetition(a));
    positionHistory = {a.hash, 1, a.hash}; rootHistorySize = 1;
    assert(isRepetition(a)); // a cycle in the current search
    rootHistorySize = 0;
    assert(insufficientMaterial(fen("7k/8/8/8/5b2/8/8/2B1K3 w - - 0 1")));
    resetSearch(); b = fen("7k/8/8/8/5b2/8/8/2B1K3 w - - 0 1");
    positionHistory = {b.hash}; corrHist[b.side][corrIndex(b)] = CORR_MAX;
    assert(negamax(b, 3, -INF_SCORE, INF_SCORE, 1, true) == 0);

    resetSearch(); b = fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    positionHistory = {b.hash}; assert(quiescence(b, -INF_SCORE, INF_SCORE, 1) == 0);
    resetSearch(); b = fen("7k/6Q1/5K2/8/8/8/8/8 b - - 100 1");
    positionHistory = {b.hash}; assert(negamax(b, 1, -INF_SCORE, INF_SCORE, 1, true) == -MATE_VALUE+1);
    resetSearch(); positionHistory = {b.hash}; assert(quiescence(b, -INF_SCORE, INF_SCORE, 1) == -MATE_VALUE+1);
    resetSearch(); b = fen("7k/8/8/8/8/8/8/KQ6 w - - 100 1");
    positionHistory = {b.hash}; assert(quiescence(b, -INF_SCORE, INF_SCORE, 1) == 0);

    // The game history and equivalent FEN must produce identical fresh fixed-depth searches.
    resetSearch(); setupStartPosition(a); positionHistory = {a.hash};
    istringstream game("g1f3 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 d2d4 e8g8 f1e2 e7e5 e1g1 f8e8 d4d5 a7a5 f3e1 b8a6 f2f3 f6h5 g2g3 c8h3 f1f2 f7f5 e2f1 h3f1 f2f1 f5f4 g1g2 a6c5 b2b3 h5f6 c1a3 f6d7 d1e2 g7h6 a1d1 e8f8 f1h1 f8f7 g3g4 h6g5 c3b5 g5h4 h2h3 h7h5 e1d3 c5d3 e2d3 a8c8 c4c5 d6c5 d3c4 d8f6 a3c5 d7c5 c4c5 f6d8 d1c1 d8d7 h1d1 a5a4 b3a4 h5g4 h3g4 f7h7 d5d6 c7c6 c5c4 d7f7 c4f7 g8f7 d6d7 c8b8 c1c5 h4e7 b5d6 e7d6 d1d6");
    string token; while (game >> token) move(a, token);
    b = fen("1r6/1p1P1k1r/2pR2p1/2R1p3/P3PpP1/5P2/P5K1/8 b - - 0 40");
    assert(a.hash == b.hash && a.fullmoveNumber == b.fullmoveNumber && a.halfmoveClock == b.halfmoveClock);
    assert(memcmp(a.mailbox, b.mailbox, sizeof(a.mailbox)) == 0);
    assert(memcmp(a.nnAcc, b.nnAcc, sizeof(a.nnAcc)) == 0);
    searchMaxDepth = 8; uciMode = true;
    ostringstream sink; streambuf* original = cout.rdbuf(sink.rdbuf());
    SearchStats first, second; Move m1 = searchRoot(a, 10000000, first);
    resetSearch(); positionHistory = {b.hash};
    Move m2 = searchRoot(b, 10000000, second);
    cout.rdbuf(original);
    assert(m1 == m2 && first.nodes == second.nodes && first.score == second.score && first.depth == second.depth);
    cout << "regression tests passed; game position depth 8 move " << moveToStr(m1) << "\n";
}
