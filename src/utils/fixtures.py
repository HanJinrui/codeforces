"""合成 MVP 数据（离线跑通用）。

生成结构与 open-r1/codeforces + codeforces-submissions 对齐的小规模数据，
覆盖 dp 下的多个 subtype，便于验证聚类、正例/hard negative 的选取逻辑。
真实放量时把 mvp.use_fixtures 设为 false，改走 s01 的 HF 加载分支。
"""
from __future__ import annotations

import random

# 每个 subtype 一段有辨识度的代码骨架（让静态特征/embedding 可区分）
_SUBTYPE_CODE = {
    "knapsack_01": {
        "py": (
            "import sys\n"
            "def main():\n"
            "    n, W = map(int, input().split())\n"
            "    w = list(map(int, input().split()))\n"
            "    v = list(map(int, input().split()))\n"
            "    dp = [0]*(W+1)\n"
            "    for i in range(n):\n"
            "        for cap in range(W, w[i]-1, -1):\n"
            "            dp[cap] = max(dp[cap], dp[cap-w[i]] + v[i])\n"
            "    print(dp[W])\n"
            "main()\n"
        ),
        "cpp": (
            "#include <bits/stdc++.h>\nusing namespace std;\n"
            "int dp[100005];\n"
            "int main(){int n,W;cin>>n>>W;vector<int>w(n),v(n);\n"
            "for(auto&x:w)cin>>x;for(auto&x:v)cin>>x;\n"
            "for(int i=0;i<n;i++)for(int c=W;c>=w[i];c--)dp[c]=max(dp[c],dp[c-w[i]]+v[i]);\n"
            "cout<<dp[W];}\n"
        ),
        "tags": ["dp", "bitmasks"],
        "editorial": "经典 0/1 背包：dp[cap] 表示容量 cap 下的最大价值，逆序枚举容量保证每件物品只取一次。复杂度 O(nW)。",
    },
    "interval_dp": {
        "py": (
            "def main():\n"
            "    n = int(input())\n"
            "    a = list(map(int, input().split()))\n"
            "    dp = [[0]*n for _ in range(n)]\n"
            "    for length in range(2, n+1):\n"
            "        for l in range(0, n-length+1):\n"
            "            r = l+length-1\n"
            "            dp[l][r] = min(dp[l][k]+dp[k+1][r] for k in range(l, r))\n"
            "    print(dp[0][n-1])\n"
            "main()\n"
        ),
        "cpp": (
            "#include <bits/stdc++.h>\nusing namespace std;\n"
            "long long dp[505][505];\n"
            "int main(){int n;cin>>n;vector<long long>a(n);for(auto&x:a)cin>>x;\n"
            "for(int len=2;len<=n;len++)for(int l=0;l+len-1<n;l++){int r=l+len-1;\n"
            "dp[l][r]=LLONG_MAX;for(int k=l;k<r;k++)dp[l][r]=min(dp[l][r],dp[l][k]+dp[k+1][r]);}\n"
            "cout<<dp[0][n-1];}\n"
        ),
        "tags": ["dp"],
        "editorial": "区间 DP：dp[l][r] 表示合并区间 [l,r] 的最优代价，按区间长度从小到大转移，枚举断点 k。复杂度 O(n^3)。",
    },
    "tree_dp": {
        "py": (
            "import sys\n"
            "sys.setrecursionlimit(300000)\n"
            "def main():\n"
            "    n = int(input())\n"
            "    g = [[] for _ in range(n)]\n"
            "    for _ in range(n-1):\n"
            "        u, v = map(int, input().split())\n"
            "        g[u].append(v); g[v].append(u)\n"
            "    dp = [0]*n\n"
            "    def dfs(u, p):\n"
            "        for v in g[u]:\n"
            "            if v != p:\n"
            "                dfs(v, u)\n"
            "                dp[u] += max(dp[v], 1)\n"
            "    dfs(0, -1)\n"
            "    print(dp[0])\n"
            "main()\n"
        ),
        "cpp": (
            "#include <bits/stdc++.h>\nusing namespace std;\n"
            "vector<int> g[100005]; long long dp[100005];\n"
            "void dfs(int u,int p){for(int v:g[u])if(v!=p){dfs(v,u);dp[u]+=max(dp[v],1LL);}}\n"
            "int main(){int n;cin>>n;for(int i=0;i<n-1;i++){int u,v;cin>>u>>v;g[u].push_back(v);g[v].push_back(u);}dfs(0,-1);cout<<dp[0];}\n"
        ),
        "tags": ["dp", "trees", "dfs and similar"],
        "editorial": "树形 DP：在 dfs 回溯时合并子树信息，dp[u] 由其子节点 dp[v] 转移而来。复杂度 O(n)。",
    },
    "bitmask_dp": {
        "py": (
            "def main():\n"
            "    n = int(input())\n"
            "    cost = [list(map(int, input().split())) for _ in range(n)]\n"
            "    INF = float('inf')\n"
            "    dp = [[INF]*n for _ in range(1<<n)]\n"
            "    dp[1][0] = 0\n"
            "    for mask in range(1<<n):\n"
            "        for u in range(n):\n"
            "            if dp[mask][u] == INF: continue\n"
            "            for v in range(n):\n"
            "                if not (mask>>v)&1:\n"
            "                    nm = mask|(1<<v)\n"
            "                    dp[nm][v] = min(dp[nm][v], dp[mask][u]+cost[u][v])\n"
            "    print(min(dp[(1<<n)-1]))\n"
            "main()\n"
        ),
        "cpp": (
            "#include <bits/stdc++.h>\nusing namespace std;\n"
            "int dp[1<<18][18];\n"
            "int main(){int n;cin>>n;vector<vector<int>>c(n,vector<int>(n));for(auto&r:c)for(auto&x:r)cin>>x;\n"
            "memset(dp,0x3f,sizeof dp);dp[1][0]=0;\n"
            "for(int mask=0;mask<(1<<n);mask++)for(int u=0;u<n;u++)if(dp[mask][u]<1e9)for(int v=0;v<n;v++)if(!((mask>>v)&1)){int nm=mask|(1<<v);dp[nm][v]=min(dp[nm][v],dp[mask][u]+c[u][v]);}\n"
            "int ans=2e9;for(int u=0;u<n;u++)ans=min(ans,dp[(1<<n)-1][u]);cout<<ans;}\n"
        ),
        "tags": ["dp", "bitmasks"],
        "editorial": "状压 DP：用 mask 表示已访问集合，dp[mask][u] 表示在 u 结束、访问集合为 mask 的最优解。复杂度 O(2^n * n^2)。",
    },
    "digit_dp": {
        "py": (
            "import sys\n"
            "from functools import lru_cache\n"
            "def main():\n"
            "    N = input().strip()\n"
            "    digits = list(map(int, N))\n"
            "    @lru_cache(maxsize=None)\n"
            "    def go(pos, tight, cnt):\n"
            "        if pos == len(digits):\n"
            "            return cnt\n"
            "        hi = digits[pos] if tight else 9\n"
            "        res = 0\n"
            "        for d in range(0, hi+1):\n"
            "            res += go(pos+1, tight and d==hi, cnt + (d==3))\n"
            "        return res\n"
            "    print(go(0, True, 0))\n"
            "main()\n"
        ),
        "cpp": (
            "#include <bits/stdc++.h>\nusing namespace std;\n"
            "string s; long long memo[20][2][20];\n"
            "long long go(int pos,int tight,int cnt){if(pos==(int)s.size())return cnt;\n"
            "long long&r=memo[pos][tight][cnt];if(r>=0)return r;r=0;int hi=tight?s[pos]-'0':9;\n"
            "for(int d=0;d<=hi;d++)r+=go(pos+1,tight&&d==hi,cnt+(d==3));return r;}\n"
            "int main(){cin>>s;memset(memo,-1,sizeof memo);cout<<go(0,1,0);}\n"
        ),
        "tags": ["dp"],
        "editorial": "数位 DP：按位枚举，状态含 (位置, 是否贴上界, 已统计量)，记忆化转移。复杂度与位数线性相关。",
    },
}

_SUBTYPES = list(_SUBTYPE_CODE.keys())


def _statement(idx: int, subtype: str) -> dict:
    return {
        "title": f"Problem {idx}: {subtype.replace('_', ' ').title()}",
        "description": (
            f"You are given a structured input. This task is a {subtype} style "
            "dynamic programming problem. Compute the required optimal value."
        ),
        "input_format": "The first line contains integers describing the instance.",
        "output_format": "Output a single integer, the optimal value.",
        "note": "Constraints are small enough for the intended DP.",
    }


def generate_fixtures(n_problems: int, seed: int = 42) -> dict:
    """返回 {'problems': [...], 'accepted': [...], 'incorrect': [...]}。"""
    rng = random.Random(seed)
    problems, accepted, incorrect = [], [], []

    for i in range(n_problems):
        subtype = _SUBTYPES[i % len(_SUBTYPES)]
        spec = _SUBTYPE_CODE[subtype]
        contest_id = 9000 + (i // 6)
        index = "ABCDEF"[i % 6]
        pid = f"{contest_id}/{index}"
        stmt = _statement(i, subtype)
        rating = rng.choice([1300, 1500, 1700, 1900, 2100, 2300])

        problems.append(
            {
                "id": pid,
                "aliases": [],
                "contest_id": contest_id,
                "title": stmt["title"],
                "description": stmt["description"],
                "input_format": stmt["input_format"],
                "output_format": stmt["output_format"],
                "note": stmt["note"],
                "editorial": spec["editorial"],
                "rating": rating,
                "tags": list(spec["tags"]),
                "time_limit": 2.0,
                "memory_limit": 256,
                "interaction_format": "",
                "executable": True,
                "official_tests": [
                    {"input": "1 1\n1\n1\n", "output": "1\n"},
                    {"input": "2 3\n1 2\n2 3\n", "output": "3\n"},
                ],
                "official_tests_complete": True,
                "generated_checker": "",
                "generated_tests": rng.choice([0, 5, 20]),
                "_true_subtype": subtype,  # 仅 fixtures 用于自检，真实数据没有
            }
        )

        # 每题 3-5 份 accepted（python + cpp 混合）
        n_acc = rng.randint(3, 5)
        for j in range(n_acc):
            lang_py = j == 0 or rng.random() < 0.3
            accepted.append(
                {
                    "problem_id": pid,
                    "source": spec["py"] if lang_py else spec["cpp"],
                    "programmingLanguage": "Python 3" if lang_py else "GNU C++17",
                    "verdict": "OK",
                    "passedTestCount": rng.randint(20, 60),
                    "timeConsumedMillis": rng.randint(30, 900),
                    "memoryConsumedBytes": rng.randint(1_000_000, 60_000_000),
                }
            )

        # 1-2 份 incorrect（失败例占位）
        for _ in range(rng.randint(1, 2)):
            broken = spec["py"].replace("max(", "min(", 1)  # 制造一个算法性错误
            incorrect.append(
                {
                    "problem_id": pid,
                    "source": broken,
                    "programmingLanguage": "Python 3",
                    "verdict": rng.choice(["WRONG_ANSWER", "TIME_LIMIT_EXCEEDED"]),
                    "passedTestCount": rng.randint(1, 15),
                    "timeConsumedMillis": rng.randint(30, 2000),
                    "memoryConsumedBytes": rng.randint(1_000_000, 60_000_000),
                }
            )

    return {"problems": problems, "accepted": accepted, "incorrect": incorrect}
