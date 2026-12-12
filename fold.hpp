#pragma once
// Square map folding. The spiral, cycle convention and central symmetry
// reduction follow gsitcia's method as used in old/sym_fold.cpp.
// The outer ring is solved as a sequence of residual noncrossing problems.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace folding {
using Byte = uint8_t;
using U64 = uint64_t;
using Wide = unsigned __int128;
using Clock = std::chrono::steady_clock;

inline std::string decimal(Wide x) {
    std::string s;
    do { s += char('0' + x % 10); x /= 10; } while (x);
    return {s.rbegin(), s.rend()};
}

template<class M> constexpr M bit(int i) { return M(1) << i; }
template<class M> inline int first(M x) {
    if constexpr (sizeof(M) > 8) {
        if (!U64(x)) return 64 + std::countr_zero(U64(x >> 64));
    }
    return std::countr_zero(U64(x));
}
template<class M> inline int size_of_set(M x) {
    if constexpr (sizeof(M) > 8)
        return std::popcount(U64(x)) + std::popcount(U64(x >> 64));
    else return std::popcount(x);
}

// Cell numbers run from the centre to the upper left corner. The inner
// square and all intermediate squares are initial segments.
template<int N> struct Square {
    static constexpr int V = N*N, M = (N-2)*(N-2);
    using Cycle = std::array<Byte,V>;
    Cycle mate[4]{}, symmetry[8]{};
    int prev[V]{}, spoke[V]{}, anchor[V]{};

    Square() {
        int grid[N][N]{};
        int x=0,y=0,dx=1,dy=0;
        for (int i=V-1;i>=0;--i) {
            grid[x][y]=i;
            int u=x+dx,w=y+dy;
            if (u<0 || u>=N || w<0 || w>=N || grid[u][w]) {
                std::swap(dx,dy);
                dx=-dx;
            }
            x+=dx; y+=dy;
        }
        for (auto &a:mate) a.fill(V);
        for (int r=0;r<N;r++) for (int s=0;s<N;s++) {
            int i=grid[r][s];
            auto join=[&](int p,int j){ mate[p][i]=j; mate[p][j]=i; };
            if (r) join(r%2,grid[r-1][s]);
            if (s) join(2+s%2,grid[r][s-1]);
            for (int b=0;b<8;b++) {
                int u=(b&1)?N-1-r:r, w=(b&2)?N-1-s:s;
                symmetry[b][i]=(b&4)?grid[w][u]:grid[u][w];
            }
        }
        for (int i=M;i<V;i++) {
            spoke[i]=-1;
            for (int p=0;p<4;p++) {
                int j=mate[p][i];
                if (j<M) { spoke[i]=p; anchor[i]=j; }
                if (j==(i==M?V-1:i-1)) prev[i]=p;
            }
        }
    }

    // Minimal baseline used for the interior and for independent checks.
    template<class Mask> Mask allowed(const Cycle &c,int i) const {
        Mask options=bit<Mask>(i)-1;
        for (const auto &edges:mate) {
            int a=edges[i];
            if (a>=i) continue;
            Mask ok=0;
            int h=a;
            do {
                ok |= bit<Mask>(h);
                h=c[h];
                if (edges[h]<i) h=edges[h];
            } while (h!=a);
            options &= ok;
        }
        return options;
    }

    template<class Fn> bool generate(Cycle &c,int i,int end,Fn &visit) const {
        if (i==end) return visit(c);
        for (U64 mask=allowed<U64>(c,i);mask;mask&=mask-1) {
            int h=first(mask);
            c[i]=c[h]; c[h]=i;
            if (generate(c,i+1,end,visit)) return true;
            c[h]=c[i];
        }
        return false;
    }

    struct Job { Cycle cycle; int weight; };
    std::vector<Job> seeds(unsigned threads=1) const {
        // Match the archived 8x8 depth-36 case ordering. For N=7 we can
        // afford to quotient the entire 5x5 interior by all 16 symmetries.
        constexpr int side = N==7 ? 5 : (N%2 ? 3 : 4);
        constexpr int S=side*side;
        std::vector<Job> jobs;
        Cycle c{1,2};
        // The old solver visits one orientation (0,1,2). Keep the first
        // occurrence of each small orbit. For a 5x5 interior use a direct
        // canonical comparison to avoid materializing millions of cycles.
        std::vector<std::array<Byte,S>> seen;
        auto accept=[&](const Cycle &d,std::vector<Job> &out) {
            using Key=std::array<Byte,S>;
            Key original;
            std::copy_n(d.begin(),S,original.begin());
            if constexpr (S<25) {
                if (std::find(seen.begin(),seen.end(),original)!=seen.end()) return false;
            }
            int stabilizer=0;
            for (const auto &perm:symmetry) {
                Key f,r;
                for (int i=0;i<S;i++) {
                    f[perm[i]]=perm[d[i]];
                    r[perm[d[i]]]=perm[i];
                }
                if constexpr (S==25) {
                    // Canonicalize amongst orientations with 1 before 2.
                    auto earlier=[&](const Key &a) {
                        if (!(a<original)) return false;
                        int h=a[0];
                        while (h>2) h=a[h];
                        return h==1;
                    };
                    if (earlier(f)||earlier(r)) return false;
                } else {
                    seen.push_back(f); seen.push_back(r);
                }
                stabilizer += (f==original)+(r==original);
            }
            out.push_back({d,16/stabilizer});
            return false;
        };
        if constexpr (S==25) {
            if (threads>1) {
                // Partition on the 3x3 cycle and concatenate in traversal
                // order so sharding is identical for every worker count.
                std::vector<Cycle> starts;
                auto save=[&](const Cycle &d){starts.push_back(d); return false;};
                generate(c,3,9,save);
                std::vector<std::vector<Job>> pieces(starts.size());
                std::atomic<size_t> next{0};
                std::vector<std::thread> pool;
                for (unsigned t=0;t<threads;t++) pool.emplace_back([&] {
                    for (;;) {
                        size_t j=next.fetch_add(1,std::memory_order_relaxed);
                        if (j>=starts.size()) break;
                        auto collect=[&](const Cycle &d){return accept(d,pieces[j]);};
                        generate(starts[j],9,S,collect);
                    }
                });
                for (auto &worker:pool) worker.join();
                for (auto &piece:pieces) jobs.insert(jobs.end(),piece.begin(),piece.end());
                return jobs;
            }
        }
        auto collect=[&](const Cycle &d){return accept(d,jobs);};
        generate(c,3,S,collect);
        return jobs;
    }
    static constexpr int seed_depth = N==7 ? 25 : (N%2 ? 9 : 16);
};

// Masks index gaps immediately AFTER the named cell in the stack cycle.
// Chords in one matching divide the disk into faces. A face is precisely
// one orbit of gap -> successor cell -> its mate (or itself if unmatched).
template<int N> struct Border {
    using Board = Square<N>;
    using Cycle = typename Board::Cycle;
    using Mask = std::conditional_t<(N<=8),U64,Wide>;
    using Count = std::conditional_t<(N<=8),U64,Wide>;
    static constexpr int M=Board::M,V=Board::V;
    static constexpr Mask one(int h) { return bit<Mask>(h); }
    static constexpr int bits=12, slots=1<<bits;
    // Only cuts with at least N cells remaining are cached.
    using Token = std::conditional_t<(N<=8),uint32_t,U64>;
    struct Key { Token words[V]; };
    struct Entry { U64 hash; Count value; Key key; };
    struct Level {
        Cycle jump[4];
        Mask stub[4]{}, all{};
        std::unique_ptr<Entry[]> table;
    };
    const Board &board;
    Cycle c;
    Level levels[V];
    U64 lookups=0,hits=0,dead=0;

    explicit Border(const Board &b): board(b) {
        for (int i=M;i<V;i++) {
            auto &l=levels[i];
            for (int p=0;p<4;p++) {
                const auto &e=b.mate[p];
                for (int j=0;j<i;j++) l.jump[p][j]=e[j]<i?e[j]:j;
                for (int j=i;j<V;j++) if (e[j]<i) l.stub[p]|=one(e[j]);
                l.all|=l.stub[p];
            }
            if (cache_at(V-i)) l.table=std::make_unique<Entry[]>(slots);
        }
    }

    static constexpr bool cache_at(int left) {
        return left==N || left==N+3 || left==2*N-1 || left==2*N+2;
    }
    inline Mask face(const Level &l,int p,int start) const {
        const auto &jump=l.jump[p];
        Mask result=0;
        int h=start;
        do { result|=one(h); h=jump[c[h]]; } while (h!=start);
        return result;
    }

    // Every remaining cell is attached to the preceding row on page p.
    // In this special case we can label gaps locally, without scanning the
    // stack. Record reachable p faces with their stubs, then the induced
    // cyclic successor permutation on each transverse page.
    U64 last_row(const Level &l,Key &key,int &length) const {
        auto data=reinterpret_cast<Byte*>(&key);
        Byte id[V]{}, order[V];
        int count=0,t=0;
        U64 hash=1;
        auto emit=[&](int x){ data[t++]=x; hash=hash*0x1e35a7bd+x; };
        int p=board.prev[V-N];
        Mask st=l.stub[p];
        while (st) {
            int g=first(st),h=g;
            do {
                order[count]=h;
                id[h]=++count;
                if (st&one(h)) { emit(h+1); st^=one(h); }
                else emit(0);
                h=l.jump[p][c[h]];
            } while (h!=g);
            emit(255);
        }
        int axis=board.prev[V-N+1]&~1;
        for (int q=axis;q<axis+2;q++) {
            for (int j=0;j<count;j++) {
                int h=order[j];
                do { h=l.jump[q][c[h]]; } while (!id[h]);
                emit(id[h]);
            }
        }
        length=t;
        return (hash&~U64(255))|t;
    }

    // Project to the gaps lying on at least one walk through the residual
    // path, initially ignoring crossings AMONG future edges. This relaxation
    // is only used to delete impossible positions, never to count solutions.
    U64 project(int i,Key &key,int &length) const {
        const Level &l=levels[i];
        Mask d[V],f[4][V], known[4]{};
        auto get=[&](int p,int g) {
            if (!(known[p]&one(g))) {
                Mask b=face(l,p,g);
                known[p]|=b;
                for (Mask x=b;x;x&=x-1) f[p][first(x)]=b;
            }
            return f[p][g];
        };
        auto expand=[&](int p,Mask a) {
            Mask out=0;
            while (a) { Mask b=get(p,first(a)); out|=b; a&=~b; }
            return out;
        };
        Mask walk=get(board.prev[i],i-1);
        for (int j=i;j<V;j++) {
            if (board.spoke[j]>=0) walk&=get(board.spoke[j],board.anchor[j]);
            if (!walk) return 0;
            d[j]=walk;
            if (j+1<V) walk=expand(board.prev[j+1],walk);
        }
        walk&=get(board.prev[M],M);
        if (!walk) return 0;
        Mask used=walk,need[4];
        std::copy_n(l.stub,4,need);
        need[board.prev[M]]|=walk;
        need[board.prev[V-1]]|=walk;
        for (int j=V-2;j>=i;j--) {
            walk=d[j]&expand(board.prev[j+1],walk);
            used|=walk;
            if (board.spoke[j]>=0) need[board.spoke[j]]|=walk;
            need[board.prev[j]]|=walk;
            need[board.prev[j+1]]|=walk;
        }

        // Each token is an optional fixed endpoint, followed by an
        // optional gap. Its four labels identify the faces of interest.
        // A zero label disallows using the gap on that page.
        constexpr int width=N<=8?6:7;
        Mask keep=used|l.all;
        Byte label[4][V]{};
        int h=i-1,t=0;
        U64 hash=0xc5311;
        do {
            if (keep&one(h)) {
                Token a=(l.all&one(h)?h:V)+(used&one(h)?0:128);
                for (int p=0;p<4;p++) {
                    a<<=width;
                    if (need[p]&one(h)) {
                        Byte &id=label[p][first(f[p][h])];
                        if (!id) id=t+1;
                        a|=id;
                    }
                }
                key.words[t++]=a;
                hash=(hash^a)*0x9e3779b97f4a7c15ULL;
            }
            h=c[h];
        } while (h!=i-1);
        length=t*sizeof(Token);
        return (hash&~U64(255))|t;
    }

    template<int I> Count search() {
        if constexpr (I>M && cache_at(V-I)) {
            Key key;
            int length;
            ++lookups;
            U64 h=(V-I==N)?last_row(levels[I],key,length):project(I,key,length);
            if (!h) { ++dead; return 0; }
            Entry &entry=levels[I].table[h>>(64-bits)];
            // The low byte of the hash includes the exact key length
            // (in tokens for project, bytes for last_row).
            if (entry.hash==h && std::memcmp(&key,&entry.key,length)==0) {
                ++hits;
                return entry.value;
            }
            Count r=advance<I>();
            std::memcpy(&entry.key,&key,length);
            entry.hash=h;
            entry.value=r;
            return r;
        } else return advance<I>();
    }

    template<int I> inline Count advance() {
        const Level &l=levels[I];
        Mask choices;
        if constexpr (I==M) choices=one(I)-1;
        else choices=face(l,board.prev[I],I-1);
        if constexpr ((I-M+1)%(N-1)!=0)
            choices&=face(l,board.spoke[I],board.anchor[I]);
        if constexpr (I==V-1) {
            return size_of_set(choices&face(l,board.prev[M],M));
        } else {
            Count sum=0;
            for (;choices;choices&=choices-1) {
                int h=first(choices);
                c[I]=c[h]; c[h]=I;
                sum+=search<I+1>();
                c[h]=c[I];
            }
            return sum;
        }
    }

    // Cheap orientation estimate. Try one strip (and for even N two
    // further cells) before committing to a traversal of the outer ring.
    int trial(int i,int end) {
        Mask b=i==M?one(M)-1:face(levels[i],board.prev[i],i-1);
        if (board.spoke[i]>=0) b&=face(levels[i],board.spoke[i],board.anchor[i]);
        if (i+1==end) return size_of_set(b);
        int count=0;
        while (b && count<100000) {
            int h=first(b); b&=b-1;
            c[i]=c[h]; c[h]=i;
            count+=trial(i+1,end);
            c[h]=c[i];
        }
        return count;
    }
    void choose_orientation(const Cycle &input) {
        auto orient=[&](int b) {
            const auto &perm=board.symmetry[b];
            for (int j=0;j<M;j++) c[perm[j]]=perm[input[j]];
        };
        int best=0;
        double cost[8],minimum=1e60;
        for (int b=0;b<8;b++) {
            // An isolated strip has the same insertion count from
            // either end. With a capped trial this is still a heuristic.
            if constexpr (N%2==1) {
                int reversed=b^((b&4)?1:2);
                if (reversed<b) {
                    cost[b]=cost[reversed];
                    continue;
                }
            }
            orient(b);
            cost[b]=1+trial(M,M+N-2+(N%2?0:2));
        }
        for (int b=0;b<8;b++) {
            double score=cost[b]*cost[b^((b&4)?5:6)]*std::sqrt(cost[b^3]);
            if (score<minimum) { minimum=score; best=b; }
        }
        orient(best);
    }
    Count solve(const Cycle &input) {
        choose_orientation(input);
        return search<M>();
    }
};

// select_cycle() uses the chosen orientation left in c by solve(). For every
// insertion we know the size of each child subtree, so we can follow the
// given rank without generating all earlier stacks.
template<int I,int N>
void select_cycle(Border<N> &solver,U64 rank) {
    using Board=Square<N>;
    if constexpr (I<Board::V) {
        auto &c=solver.c;
        U64 b=solver.board.template allowed<U64>(c,I);
        for (;b;b&=b-1) {
            int g=first(b);
            c[I]=c[g]; c[g]=I;
            U64 count=1;
            if constexpr (I+1<Board::V) count=solver.template search<I+1>();
            if (rank<count) {
                select_cycle<I+1>(solver,rank);
                return;
            }
            rank-=count;
            c[g]=c[I];
        }
        throw std::logic_error("rank outside subtree");
    }
}

} // namespace folding
