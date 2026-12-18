# Mathematical foundations of obstacle avoidance

The eight lessons follow one car from a velocity command to a decision based on lidar. Lessons 1–3 explain how to move, lesson 4 checks the motion equations, lessons 5–7 turn measurements into a map, and lesson 8 uses that map to choose a command.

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

### A. Inflate blocked space

Let $B$ contain every nonfree cell and everything outside the map. A disk of radius $r$ centered at $p$ overlaps blocked space if some $b\in B$ satisfies $\|p-b\|\le r$. Equivalently, $p$ lies in the Minkowski sum $B\oplus D_r$, the union of radius-$r$ disks around blocked points.

The script adds a 0.10 m margin to the 0.52 m chassis radius. The discrete radius is

$$
m=\left\lceil\frac{0.52+0.10}{0.10}\right\rceil=7.
$$

The inflated Boolean mask at row $j$, column $k$ is

$$
I[j,k]=\bigvee_{a_1^2+a_2^2\le m^2} B[j+a_1,k+a_2].
$$

The logical OR asks whether any blocked neighbor falls within the integer disk. This is why the plot's shaded area extends beyond the black lidar returns. It includes unknown space and its surroundings, too. The grid uses cell offsets, so it approximates continuous footprint clearance.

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
