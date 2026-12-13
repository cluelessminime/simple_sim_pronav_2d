import numpy as np

def state_derivative(
        t: float,            #time
        y: np.ndarray,       #current state y = [r_Px, r_Py, v_Px, v_Py, r_Tx, r_Ty, v_Tx, v_Ty]
        Ngain: float,        #pronav gain
        accel_target: float, #target  acceleration
        HE_rad: float,       #heading error
        pronav_type: str,    #"True" or "Pure"
) -> np.ndarray:

    #pre allocate memory
    dy = np.zeros_like(y)

    #state pointers
    sel_r_Px = 0
    sel_r_Py = 1

    sel_v_Px = 2
    sel_v_Py = 3

    sel_r_Tx = 4
    sel_r_Ty = 5

    sel_v_Tx = 6
    sel_v_Ty = 7

    #pursuer and target velocity magnitudes
    V_P = np.sqrt(y[sel_v_Px]**2 + y[sel_v_Py]**2)
    V_T = np.sqrt(y[sel_v_Tx]**2 + y[sel_v_Ty]**2)

    #pursuer to target variables
    r_TPx = y[sel_r_Tx] - y[sel_r_Px]
    r_TPy = y[sel_r_Ty] - y[sel_r_Py]
    v_TPx = y[sel_v_Tx] - y[sel_v_Px]
    v_TPy = y[sel_v_Ty] - y[sel_v_Py]

    #angles
    beta = np.atan(y[sel_v_Ty]/y[sel_v_Tx])
    gamma = np.atan2(y[sel_v_Py], y[sel_v_Px])
    lambda_ = np.atan2(r_TPy, r_TPx)
    dlambda_ = (r_TPx * v_TPy - r_TPy * v_TPx) / (r_TPx**2 + r_TPy**2)
    #lead = np.asin((V_T/V_P) * np.sin(beta + lambda_)) - HE_rad

    #calculate deltas
    dy[sel_r_Px] = y[sel_v_Px]
    dy[sel_r_Py] = y[sel_v_Py]

    dy[sel_r_Tx] = y[sel_v_Tx]
    dy[sel_r_Ty] = y[sel_v_Ty]

    dy[sel_v_Tx] = accel_target * np.sin(beta)
    dy[sel_v_Ty] = accel_target * np.cos(beta)

    if pronav_type == "True":
        V_C = - (r_TPx*v_TPx - r_TPy*v_TPy) / np.sqrt(r_TPx**2 + r_TPy**2)
        accel_pursuer = Ngain * V_C * dlambda_
        dy[sel_v_Px] = -accel_pursuer * np.sin(lambda_)
        dy[sel_v_Py] = accel_pursuer * np.cos(lambda_)
    elif pronav_type == "Pure":
        accel_pursuer = Ngain * V_P * dlambda_
        dy[sel_v_Px] = -accel_pursuer * np.sin(gamma) 
        dy[sel_v_Py] = accel_pursuer * np.cos(gamma)
    else:
        print("The ProNav type must either be 'True' or 'Pure'.")
        return
    
    return dy