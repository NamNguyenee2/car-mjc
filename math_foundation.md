# Mathematical foundations of obstacle avoidance

These nine lessons connect motion control, lidar sensing and route planning. Lessons 1–3 model the robot and car, lesson 4 checks numerical integration, and lessons 5–7 turn lidar measurements into a map. Lesson 8 selects a local command. Lesson 9 finds a global route around obstacles.

**Reading convention.** Positions are column vectors in meters. Time is in seconds. Angles are in radians unless marked with a degree symbol. Positive yaw turns left. The world frame $W$ stays fixed. The body frame $B$ moves with the car, with $+x$ forward and $+y$ left. The lidar frame $S$ has the same orientation as the body in these lessons.

| Symbol | Python | Meaning |
|---|---|---|
| $p=(x,y)^T$, $g$ | `pos`, `goal` | Reference position and target in the same frame |
| $\theta$, $v$, $\delta$ | `theta`, `v`, `steering` | Heading, forward speed and front steering angle |
| $L$, $h$ | `wheel_base`, `dt` | Axle separation and integration step |
| $\|a\|_2$ | `np.linalg.norm(a)` | Euclidean length $\sqrt{a_x^2+a_y^2}$ |
| $\operatorname{clip}(a,l,u)$ | `np.clip(a, l, u)` | $\min(u,\max(l,a))$ |

Python integrates the motion and writes the pose into `mocap_pos` and `mocap_quat`. `mj_forward()` refreshes derived geometry such as sensor positions. MuJoCo also computes ray intersections. The motion model here omits tire forces, slip and motor dynamics.

## 1. Position control and artificial potential fields

[Lesson 1 code](lesson_01/lesson_01.py) · **How do we turn a goal and a known obstacle into a velocity?**

The disk can translate freely in the plane. With $\dot p=u$, forward Euler gives $p_{k+1}=p_k+h u_k$. Choose a goal potential and move along its negative gradient.

$$
U_a(p)=\frac{k_p}{2}\|p-g\|^2,\qquad
u_a=-\nabla U_a=k_p(g-p).
$$

With attraction alone and no speed limit, the error $e_k=g-p_k$ obeys $e_{k+1}=(1-hk_p)e_k$. It converges when $0<hk_p<2$. With $h=0.01$ and $k_p=5$, each unsaturated step leaves 95% of the previous error.

For obstacle center $o$, obstacle radius $r_o$ and disk radius $r_b$, define the gap between surfaces and the outward unit vector.

$$
d=\|p-o\|-r_o-r_b,\qquad n=\nabla d=\frac{p-o}{\|p-o\|}.
$$

For $0<d<d_0$, choose $U_r=\tfrac{k_r}{2}(1/d-1/d_0)^2$. The chain rule gives

$$
u_r=-\frac{dU_r}{dd}\nabla d
=k_r\left(\frac1d-\frac1{d_0}\right)\frac{n}{d^2}.
$$

Outside the influence distance $d_0$, set $u_r=0$. At $d\le0$ the disks touch or overlap. The code stops and also floors small positive denominators for numerical stability. Combine the vectors before limiting speed.

$$
a=u_a+u_r,\qquad u=\frac{a}{\max(1,\|a\|/v_{\max})}.
$$

**Why can it stop early?** For the ideal gradient flow, $\dot U=-\|\nabla U\|^2\le0$. This guarantees descent but permits stationary points away from the goal. On the centerline, opposing vectors can cancel with zero lateral command. That equilibrium can even be a saddle. Offsetting the obstacle breaks the symmetry.

## 2. Unicycle and heading feedback

[Lesson 2 code](lesson_02/lesson_02.py) · **What if the robot cannot slide sideways?**

Define the forward and lateral unit vectors $b=(\cos\theta,\sin\theta)^T$ and $b_\perp=(-\sin\theta,\cos\theta)^T$. The unicycle obeys

$$
\dot p=vb,\qquad \dot\theta=\omega,\qquad b_\perp^T\dot p=0.
$$

For a nonzero desired velocity $u$ from lesson 1, extract its angle and wrap the error to the shortest signed turn.

$$
\theta_d=\operatorname{atan2}(u_y,u_x),\quad
e_\theta=\operatorname{atan2}(\sin(\theta_d-\theta),\cos(\theta_d-\theta)).
$$

$$
\omega=\operatorname{clip}(k_\theta e_\theta,-\omega_{\max},\omega_{\max}),
\qquad v=\max(0,b^Tu)=\|u\|\max(0,\cos e_\theta).
$$

The dot product projects the command onto the forward axis. At $60^\circ$ the robot uses half speed. At $120^\circ$ it turns in place. For zero desired speed, set both inputs to zero.

**Pose check.** A yaw angle $\theta$ has MuJoCo quaternion $(w,x,y,z)=(\cos(\theta/2),0,0,\sin(\theta/2))$. At zero heading this is $(1,0,0,0)$. A pure yaw leaves the vertical axis fixed.

## 3. Kinematic bicycle model

[Lesson 3 code](lesson_03/lesson_03.py) · **How does steering constrain the path?**

The state reference moves to the rear-axle midpoint. The front axle is at $p_f=p+Lb$. Differentiation gives $\dot p_f=vb+L\dot\theta b_\perp$. With no lateral slip, this velocity points along the steered wheel. Its lateral-to-forward ratio is $\tan\delta$ for nonzero forward speed.

$$
\dot x=v\cos\theta,\qquad \dot y=v\sin\theta,\qquad
\dot\theta=\frac{v}{L}\tan\delta.
$$

The controller sets $\delta=\operatorname{clip}(k_\delta e_\theta,-\delta_{\max},\delta_{\max})$. It scales the desired speed by $0.3+0.7\max(0,\cos e_\theta)$. This heuristic keeps a nonzero command moving through a turn. At $v=0$ the car cannot change heading.

$$
\kappa=\frac{\tan\delta}{L},\qquad
R_{\min}=\frac{L}{\tan\delta_{\max}}=\frac{0.4}{\tan30^\circ}\approx0.693\ \mathrm m.
$$

**Geometry check.** The box extends from $-0.1$ to $0.5$ m longitudinally and $\pm0.14$ m laterally. Its farthest corner is $\sqrt{0.5^2+0.14^2}=0.5192$ m from the rear axle. Lesson 3 still uses a 0.2 m radius, which leaves the nose outside the collision approximation. Lessons 6 and 8 use 0.52 m.

## 4. Euler, RK4 and an analytical reference

[Lesson 4 code](lesson_04/lesson_04.py) · **How much error comes from integration?**

Write $q=(x,y,\theta)^T$ and let $f(q)$ be the bicycle derivatives with inputs held constant. Euler takes one slope, $q_{k+1}=q_k+h f(q_k)$. The active RK4 implementation averages four slopes.

$$
\begin{aligned}
k_1&=f(q_k), & k_2&=f(q_k+hk_1/2),\\
k_3&=f(q_k+hk_2/2), & k_4&=f(q_k+hk_3),\\
q_{k+1}&=q_k+\frac{h}{6}(k_1+2k_2+2k_3+k_4).
\end{aligned}
$$

Only the intermediate heading affects the slopes here because $f$ does not depend on $x,y$. With constant $\omega=v\tan\delta/L$, integrate $\theta(t)=\theta_0+\omega t$ first, then integrate the forward velocity.

$$
\begin{aligned}
x(t)&=x_0+\frac v\omega[\sin(\theta_0+\omega t)-\sin\theta_0],\\
y(t)&=y_0+\frac v\omega[\cos\theta_0-\cos(\theta_0+\omega t)].
\end{aligned}
$$

For $\omega=0$, use $p(t)=p_0+vt b(\theta_0)$ to avoid division by zero. At $v=1$ m/s and $\delta=-10^\circ$, the signed radius is about $-2.27$ m. The negative sign indicates a right turn.

**Experiment.** At a fixed final time compare $E(h)=\|p_{\rm numerical}(T)-p_{\rm exact}(T)\|$. Halving $h$ typically reduces Euler error by about 2 and RK4 error by about 16 in the smooth convergence regime. Roundoff can hide the improvement. This checks integration of the assumed model.

## 5. Lidar rays and range measurements

[Lesson 5 code](lesson_05/lesson_05.py) · **What does one beam measure?**

Beam $i$ has local angle $\alpha_i=-180^\circ+2^\circ i$ for $i=0,\ldots,179$. The code converts degrees to radians. Let $s$ be the world position of the sensor and $\psi$ its yaw.

$$
R(\psi)=\begin{bmatrix}\cos\psi&-\sin\psi\\\sin\psi&\cos\psi\end{bmatrix},
\quad d_i^S=\begin{bmatrix}\cos\alpha_i\\\sin\alpha_i\end{bmatrix},
\quad p_i^W(\rho)=s+\rho R(\psi)d_i^S.
$$

The ray starts at $s$. Rotation changes its direction. Since $\|d_i^S\|=1$, the ray parameter $\rho$ is distance in meters. The ideal range is the smallest $\rho\ge0$ at which the ray intersects a visible surface at sensor height. The Python implementation uses the 3D rotation with a zero vertical beam component and excludes the robot body.

**Worked forward beam.** The sensor starts at $(-1.8,0)$ and faces positive world $x$. The cylinder cross section satisfies $x^2+(y-0.25)^2=0.4^2$. Setting $y=0$ gives two roots. The nearer one is negative.

$$
r=1.8-\sqrt{0.4^2-0.25^2}\approx1.488\ \mathrm m.
$$

For a valid return, plot $p_i^S=r_i d_i^S$. For a miss or a hit beyond the 5 m limit, the stored range is 5 m and the hit flag is false. Use the flag to avoid drawing a fictitious wall at maximum range.

## 6. Reactive avoidance from measured surfaces

[Lesson 6 code](lesson_06/lesson_06.py) · **How does a measurement become a steering command?**

The lidar sits 0.2 m ahead of the rear axle. For the aligned mount, $\psi=\theta$ and $s=p+R(\theta)(0.2,0)^T$. A valid return becomes a world point through

$$
z_i=s+R(\psi)p_i^S.
$$

NumPy stores one point per row. Transposing the column-vector equation gives `local_points @ rotation.T + origin`. The addition broadcasts the origin across all rows.

Choose the nearest measured point to the rear axle. The closest point to the lidar can differ because the two origins are offset.

$$
i^*=\arg\min_i\|p-z_i\|,\qquad
d=\|p-z_{i^*}\|-r_b,\qquad
n=\frac{p-z_{i^*}}{\|p-z_{i^*}\|}.
$$

Use this $d,n$ in lesson 1's repulsion formula, then apply lesson 3's steering law to $k_p(g-p)+u_r$. No obstacle radius appears because $z_i$ already lies on the surface. With no valid points the repulsive term is zero.

**Check the frames.** For the forward return in lesson 5, the surface lies $1.488+0.2=1.688$ m ahead of the axle. Its individual clearance estimate is $1.688-0.52=1.168$ m. Another beam may produce a smaller value. Sparse beams can miss a nearer surface, and switching nearest points can cause steering jitter.

## 7. A local occupancy grid

[Lesson 7 code](lesson_07/lesson_07.py) · **Which parts of the scan are observed free, occupied or unknown?**

Use sensor coordinates with half-width $H=5$ m and cell size $a=0.1$ m. Each axis has $2H/a=100$ cells. For $-H\le x,y<H$, the array index is

$$
C(x,y)=(j,k),\qquad
j=\left\lfloor\frac{y+H}{a}\right\rfloor,\qquad
k=\left\lfloor\frac{x+H}{a}\right\rfloor.
$$

Row $j$ corresponds to $y$, column $k$ to $x$. The cell center is $(-H+(k+1/2)a,-H+(j+1/2)a)$. For example, the forward return $(1.488,0)$ lands in row 50, column 64, whose center is $(1.45,0.05)$.

For beam $i$, sample $\rho_n=na/2$ while $\rho_n<r_i$. Collect the in-bounds cells $C(\rho_n d_i^S)$ in a set $F$. Collect only valid hit endpoints $C(r_i d_i^S)$ in $O$. A miss contributes free samples up to the range limit under the ideal sensor assumption.

$$
G(c)=\begin{cases}
1 & c\in O,\\
0 & c\in F\setminus O,\\
-1 & \text{otherwise}.
\end{cases}
$$

Endpoint evidence wins when two beams label the same cell differently. Areas hidden behind a surface remain unknown unless another beam observes them. Half-cell sampling can skip corners. At 5 m, adjacent beams are $2r\sin(\Delta\alpha/2)\approx0.175$ m apart, wider than a cell.

**Code discrepancy.** Lesson 7 currently assigns both `UNKNOWN` and `OCCUPIED` the value `-1`. Its counts and colors cannot distinguish those classes. Lesson 8 uses the three distinct labels above. This is a single-scan map with no probability update across time.

## 8. Predictive planning on the inflated grid

[Lesson 8 code](lesson_08/lesson_08.py) · **Which constant command makes the most progress while satisfying the grid constraint?**

### A. Why inflate the map?

**The planner tracks one point, but the car occupies an area.** Imagine the rear axle is 0.40 m from a wall directly ahead. The axle lies in free space. The front bumper extends 0.50 m forward, so it already crosses the wall by 0.10 m. Even a perfectly predicted axle trajectory can miss this collision if we check only the original map.

Inflation answers a different question for every map location. If the rear axle were here, would any part of the car touch blocked space or violate our desired margin? We can compute that answer once per map and reuse it for every candidate path.

#### From car geometry to forbidden positions

Let $B$ be the closed blocked region, $p$ the rear-axle position and $F$ the car footprint expressed relative to that axle. At yaw $\theta$, the car occupies $p+R(\theta)F$. A collision occurs exactly when

$$
\begin{aligned}
(p+R(\theta)F)\cap B &\ne \varnothing\\
&\iff \exists f\in F,\ b\in B:\ p+R(\theta)f=b\\
&\iff p=b-R(\theta)f\ \text{for some }b,f\\
&\iff p\in B\oplus[-R(\theta)F].
\end{aligned}
$$

The Minkowski sum $A\oplus C=\{a+c:a\in A,\ c\in C\}$ collects all pairwise sums. The minus sign comes from solving for the axle position. It matters for this car because the nose extends farther ahead of the axle than the tail extends behind it.

For an extra margin $\epsilon$, add a disk $D_\epsilon=\{z:\|z\|_2\le\epsilon\}$ to the forbidden set. The exact rectangular footprint would require checking orientation. We simplify by enclosing the box in a disk centered at the axle.

$$
r_c=\sqrt{0.50^2+0.14^2}\approx0.5192\ \mathrm m
\quad\Longrightarrow\quad r_c\approx0.52\ \mathrm m\ \text{rounded up}.
$$

A disk is unchanged by rotation or reflection. The same 2D mask therefore works for every heading. The tradeoff is that the disk can reject narrow passages where the 0.28 m wide chassis would fit.

#### The distance constraint and the inflated set

Define $\operatorname{dist}(p,B)=\min_{b\in B}\|p-b\|_2$. The signed gap for the disk approximation outside the blocked region is $d_{\rm gap}=\operatorname{dist}(p,B)-r_c$. With $r=r_c+\epsilon$, the forbidden positions are

$$
B_{\rm inflated}=B\oplus D_r
=\{p:\operatorname{dist}(p,B)\le r\}.
$$

This convention blocks equality at the margin. For a workspace $W$, the allowed reference positions satisfy

$$
p\in W\setminus B_{\rm inflated}
\iff \operatorname{dist}(p,B)>r_c+\epsilon
\iff d_{\rm gap}>\epsilon.
$$

**Worked cylinder example.** When a circular obstacle has center $o$ and radius 0.40 m, the forbidden axle positions form a disk of radius $0.40+0.52+0.10=1.02$ m around $o$.

| Axle-to-center distance | Gap between disks | Decision with 0.10 m margin |
|---:|---:|---|
| 0.90 m | −0.02 m | Disks overlap |
| 0.97 m | 0.05 m | Disks are separate but the margin is violated |
| 1.10 m | 0.18 m | Passes this obstacle check |

The 1.02 m threshold measures distance from the **cylinder center**. Lidar endpoint cells already represent the **surface**, so the map expands by only $0.52+0.10=0.62$ m. Adding the cylinder radius again would count it twice.

#### From continuous geometry to the NumPy mask

Lesson 8 treats occupied and unknown cells as blocked. Lesson 9 starts with a known Boolean obstacle map. Both treat the exterior as blocked. At resolution $s=0.10$ m per cell, the code rounds the required expansion up to an integer.

$$
m=\left\lceil\frac{r_c+\epsilon}{s}\right\rceil
=\left\lceil\frac{0.62}{0.10}\right\rceil=7.
$$

Let $B[j,k]$ be the original Boolean mask. The inflated mask is a binary dilation with a disk of integer offsets.

$$
I[j,k]=\bigvee_{a^2+b^2\le m^2}B[j+a,k+b].
$$

The symbol $\bigvee$ means **any**. One blocked neighbor within the disk is enough. For instance, an offset $(3,4)$ is five cells away and triggers inflation. An offset $(5,5)$ is $\sqrt{50}>7$ cells away and does not trigger it.

| Python operation | Mathematical role |
|---|---|
| `grid != FREE` | Select occupied and unknown cells in lesson 8 |
| `np.pad(..., constant_values=True)` | Treat locations outside the map as blocked |
| `i**2 + j**2 <= radius**2` | Include offsets in the discrete disk |
| `inflated |= ...` | Union the shifted masks |
| `if inflated[cell]` | Reject a predicted axle position in the forbidden set |

#### How inflation changes the optimization

For a fixed initial state, let $p_k(u)$ be the predicted axle position under candidate command $u$. Let $C$ map positions to cells. The feasible command set is

$$
\mathcal U_{\rm feasible}(m)=
\{u\in\mathcal U:\ C(p_k(u))\text{ is in bounds and }I_m[C(p_k(u))]=0
\text{ for every }k=0,\ldots,N\}.
$$

For the same map and candidates, $m_2\ge m_1$ implies $\mathcal U_{\rm feasible}(m_2)\subseteq\mathcal U_{\rm feasible}(m_1)$. A larger margin can eliminate a route or leave no feasible command. Changing only the steering penalty changes the ranking of feasible commands. Lesson 9 uses the same mask to remove graph nodes before A* searches.

**Experiment.** Raise the margin from 0.10 to 0.15 m. Both give seven cells, so the mask stays identical. Raise it to 0.20 m and the radius becomes eight cells. Compare the candidate paths or the A* route. This stepwise behavior comes from rounding.

**Limits.** A seven-cell radius corresponds to 0.70 m between cell centers along an axis. Grid cells have area, predicted points can lie anywhere inside them, and the planner samples motion at discrete times. Rounding up alone does not guarantee continuous clearance. For more precise checking, measure distance to blocked cell boundaries and test the swept vehicle footprint between poses.

### B. Predict in one fixed frame

Freeze the sensor frame at scan time. The rear axle starts at $(-0.2,0)$ with relative heading zero. The world goal transforms as $g_S=R(\psi)^T(g_W-s)$. At the initial pose this gives $(3.8,0)$. Recompute it after motion if replanning.

For each $(v,\delta)$ use lesson 4's exact solution with $\omega=v\tan\delta/L$.

$$
q(t)=\begin{bmatrix}
-0.2+(v/\omega)\sin(\omega t)\\
(v/\omega)(1-\cos(\omega t))\\
\omega t
\end{bmatrix}.
$$

For $\omega=0$, use $q(t)=(-0.2+vt,0,0)^T$. The three-second horizon at 0.05 s intervals contains 60 intervals and 61 poses, including the initial state.

### C. Reject first, then score

The command set contains one stop and two speeds paired with 13 steering angles each.

$$
\mathcal U=\{(0,0)\}\cup
\left(\{0.3,0.5\}\times\{-30^\circ,-25^\circ,\ldots,30^\circ\}\right).
$$

A command is feasible only if every sampled rear-axle position maps to an in-bounds cell with $I[C(p_k)]=0$. A collision at any sample disqualifies the whole trajectory, even if its endpoint is clear.

$$
u^*=\arg\min_{u\in\mathcal U_{\rm feasible}}
\left(\|p_{60}(u)-g_S\|_2+0.01\left|\delta\frac{180}{\pi}\right|\right).
$$

The penalty uses degrees. Each extra degree must buy at least 0.01 m of improvement in terminal distance to tie a less-steered candidate. This penalizes steering magnitude. Penalizing steering changes would require the previous command. If the feasible set is empty, the script reports no feasible trajectory.

### D. Reproduce the selected command

For the current scene the planner chooses $v=0.5$ m/s and $\delta=-15^\circ$. Substitution gives $\omega\approx-0.33494$ rad/s and a final pose $(1.06003,-0.69230,-1.00481)$. The score is

$$
J=\sqrt{(1.06003-3.8)^2+(-0.69230)^2}+0.01(15)
\approx2.82608+0.15=2.97608.
$$

Stopping scores 4.0 when feasible. Driving straight at 0.5 m/s would score 2.5 by distance alone, but its path enters the inflated mask. **The hard constraint explains why the planner chooses a turn even though straight motion would end closer to the goal.**

The result is optimal only among the sampled constant commands. At maximum speed adjacent samples are 0.025 m apart. Discrete checks and a single scan cannot certify continuous collision avoidance. Receding-horizon control would apply the first short interval, acquire a fresh scan and solve again.

**Try it.** Keep the scan fixed and increase the steering penalty. The feasible paths stay the same, but their ranking can change. Increasing the inflation radius instead can remove paths from the feasible set before scoring.

## 9. Global path planning with A*

[Lesson 9 code](lesson_09/lesson_09.py) · **Why would the best route begin by moving away from the goal?**

The start is inside a U-shaped obstacle. The goal is above its closed end, and the opening faces down. A route must first go south, even though the goal lies north. A* can discover that detour because it keeps alternative routes available while searching the known map.

### A. From the inflated grid to a graph

The map spans 10 m on each axis at $s=0.1$ m per cell. Unlike the sensor-centered grid in lesson 7, the plotted origin is the lower-left corner. Node $n=(i,j)$ means row $i$, column $j$, with world center $p(n)=s(j+1/2,i+1/2)^T$.

Lesson 8's inflation gives $m=\lceil(0.52+0.10)/0.1\rceil=7$ cells. Let $I(n)$ be the inflated Boolean mask, including the boundary padding. Build the graph implicitly through `get_neighbors()`.

$$
\mathcal V=\{n\in\{0,\ldots,99\}^2:I(n)=0\},\qquad
\mathcal E=\{(n,n')\in\mathcal V^2:\|n-n'\|_1=1\}.
$$

Every edge moves one cell horizontally or vertically and costs one step. We seek a finite path $\pi=(n_0,\ldots,n_K)$ satisfying

$$
\min_{\pi,K}\sum_{k=0}^{K-1}c(n_k,n_{k+1}),\qquad
n_0=(50,50),\quad n_K=(85,50),\quad
(n_k,n_{k+1})\in\mathcal E.
$$

With $c=1$, the objective equals $K$. The physical length is $Ks$. A path with 148 nodes has 147 edges because the starting node costs no motion.

### B. Why A* adds two costs

For each discovered node, `g_score` stores the cheapest route found so far from the start. The heuristic estimates the remaining cost. The heap prioritizes the smallest sum.

$$
f(n)=g(n)+h(n),\qquad h(i,j)=|i-85|+|j-50|.
$$

At the start, $g=0$ and $h=35$. Moving north to $(51,50)$ gives $f=1+34=35$. Moving south to $(49,50)$ gives $f=1+36=37$. The northern candidate looks better at first. The southern candidate stays in `open_set`, so the planner can return to it when the wall forces a detour. **Expansion order describes the search. The vehicle follows the reconstructed path.**

### C. Bellman optimality and the update in Python

Let $V^*(n)$ denote the true minimum remaining cost. Splitting an optimal path after its first step gives the deterministic Bellman equation for reachable nodes.

$$
V^*(n_g)=0,\qquad
V^*(n)=\min_{n'\in\mathcal N(n)}[1+V^*(n')],\quad n\ne n_g.
$$

The heuristic estimates this cost-to-go. The code updates the complementary quantity, the cost from the start. For each edge from `current` to `neighbor` it performs a relaxation.

$$
g(n')\leftarrow\min\{g(n'),g(n)+1\}.
$$

Initially $g(n_0)=0$ and undiscovered costs are infinite. If `tentative_g` improves a cost, `came_from` records the predecessor and the heap receives the new priority. Following predecessors from the goal and reversing the list reconstructs the path.

### D. Why the first goal popped is optimal

**Admissibility** means $0\le h(n)\le V^*(n)$. Removing obstacles can only shorten the best route. On an empty four-connected grid, Manhattan distance is exactly the number of steps needed.

**Consistency** means $h(n)\le 1+h(n')$ on every edge. One move changes one coordinate by one, so Manhattan distance can decrease by at most one. Thus priorities along a candidate path cannot decrease.

$$
g(n)+h(n)\le g(n)+1+h(n').
$$

With this consistent heuristic, the first expansion of a node settles its shortest cost. That justifies skipping entries already in `closed_set`. When the goal is popped, $h(n_g)=0$. Any strictly cheaper route would still have a frontier node with a smaller priority, contradicting the heap ordering. Stopping when the goal is first discovered would lack this general guarantee.

### E. Check the U-shaped example

The inflated bottom of each wall reaches row 23, so the path must reach row 22 or lower. On the left, it must reach column 22 or farther left to pass the wall. The symmetric right route reaches column 78 or beyond. This gives a lower bound on the number of moves.

$$
K\ge \underbrace{(50-22)+(85-22)}_{91\text{ vertical}}
+\underbrace{2(50-22)}_{56\text{ horizontal}}=147.
$$

The script achieves that bound. The 35-step initial heuristic measures a 3.5 m unobstructed route. The actual shortest grid route is 14.7 m.

| Search on the same inflated map | Path nodes | Length | Expanded nodes |
|---|---:|---:|---:|
| A* with Manhattan distance | 148 | 14.7 m | 2,121 |
| Dijkstra with $h=0$ | 148 | 14.7 m | 5,219 |

These counts use the script's heap tie-breaking and exclude the goal, which returns before insertion into `closed_set`. The heuristic reduced search work without changing the optimal length. Equally short routes can exist.

### F. Complexity and the connection to MPC

For $V$ traversable cells and $E$ directed edges, this bounded-degree grid has $E\le4V$. With a binary heap and consistent heuristic, search takes $O((V+E)\log V)$ time and $O(V+E)$ storage in the worst case, including duplicate heap entries. On this grid those simplify to $O(V\log V)$ and $O(V)$. Map construction and inflation are separate costs.

A* supplies a sequence of positions. A bicycle-model controller also needs heading and steering feasibility. At $L=0.4$ m and $|\delta|\le30^\circ$, the minimum turn radius is about 0.693 m. A sharp grid corner demands an instantaneous heading change. For tracking, use the global path to select local reference points, predict the car's motion, and recheck footprint clearance along the resulting turns. Any smoothing must also be checked because cutting a corner can enter inflated space.
