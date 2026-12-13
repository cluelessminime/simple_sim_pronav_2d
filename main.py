import numpy as np

from visualization import plot_results, animate_trajectory
from dynamics import state_derivative

#ProNav Type
PN_type = 'True'

#parameters
accel_target = 0    #perpendicular target acceleration
Ngain        = 4    #gain
t_start      = 0    #seconds
t_final      = 12   #seconds
h            = 1e-2 #timestep

#Engagement Initial Conditions
HE        = -20             #heading error
HE_rad    = HE*np.pi/180 
beta      = 20
beta_rad  = -beta*np.pi/180

r_Tx      = 40000
r_Ty      = 10000

r_Px      = 0
r_Py      = 10000

V_P       = 3000
V_T       = 1000

#pre allocate y = [r_Px, r_Py, v_Px, v_Py, r_Tx, r_Ty, v_Tx, v_Ty]
y = np.zeros(8, dtype=float)

#state pointers
sel_r_Px = 0
sel_r_Py = 1

sel_v_Px = 2
sel_v_Py = 3

sel_r_Tx = 4
sel_r_Ty = 5

sel_v_Tx = 6
sel_v_Ty = 7

#build initial state y0
y[sel_r_Px] = r_Px
y[sel_r_Py] = r_Py

y[sel_r_Tx] = r_Tx
y[sel_r_Ty] = r_Ty

r_TPx = y[sel_r_Tx] - y[sel_r_Px]
r_TPy = y[sel_r_Ty] - y[sel_r_Py]

lambda_ = np.atan2(r_TPy, r_TPx)
lead = np.asin((V_T/V_P) * np.sin(beta_rad + lambda_)) 
gamma = lambda_ + lead + HE_rad

v_Px = V_P*np.cos(gamma)
v_Py = V_P*np.sin(gamma)

y[sel_v_Px] = v_Px
y[sel_v_Py] = v_Py

v_Tx = -V_T*np.cos(beta_rad)
v_Ty =  V_T*np.sin(beta_rad)

y[sel_v_Tx] = v_Tx
y[sel_v_Ty] = v_Ty

yout = [y.copy()]

for t in np.arange(t_start, t_final, h):
   s1 = state_derivative(t,     y,        Ngain, accel_target, HE_rad, PN_type)
   s2 = state_derivative(t+h/2, y+h*s1/2, Ngain, accel_target, HE_rad, PN_type)
   s3 = state_derivative(t+h/2, y+h*s2/2, Ngain, accel_target, HE_rad, PN_type)
   s4 = state_derivative(t+h,   y+h*s3,   Ngain, accel_target, HE_rad, PN_type)
   y = y + h*(s1 + 2*s2 + 2*s3 + s4)/6
   yout.append(y.copy())

yout = np.array(yout)

# Velocity magnitudes
V_T = np.linalg.norm(yout[:, 6:8], axis=1)
V_P = np.linalg.norm(yout[:, 2:4], axis=1)

#times
t = t_start + np.arange(len(yout)) * h

animation = animate_trajectory(
    t,
    yout[:, sel_r_Px],
    yout[:, sel_r_Py],
    yout[:, sel_r_Tx],
    yout[:, sel_r_Ty]
)

plot_results(t, yout, V_P, V_T)
