import matplotlib.pyplot as plt
import numpy as np 
import time
start_time = time.time()
start_cpu_time = time.process_time()

# Physical paramters
k = 380 #W/m.C
alpha = 11.234*10**(-5) #m^2/s
L = 0.3 #m 
H = 0.4 #m
Time = 400 #s

# Simulation Parameters
IMAX = 31 #No. of Grid points in x direction
JMAX = 41 #No. of Grid points in y direction
dx = L/(IMAX-1) 
dy = H/(JMAX-1)
dt = 0.1 #s
tolerance =  0.01 #C

#Initialze Temperature
T = np.zeros([JMAX,IMAX])

#Boundary Conditions 
T[:,0]= 0
T[:,-1] = 0 
T[0,:] = 40 
T[-1::] = 10

#Visualizing temperature
fig = plt.figure(figsize=(10,10))
axis = fig.add_subplot(1,1,1)
map = plt.pcolormesh(T,cmap='jet',vmin=-10,vmax=40)
plt.colorbar(map,ax=axis)
axis.set_ylim([0,JMAX])
axis.set_xlabel("Length") 
axis.set_ylabel("Height")

timeplot = [0,0.1,0.5,1.0,5.0,10.0,20.0,40.0]
x_axis = np.arange(0,L+dx,dx)
y_axis = np.arange(0,H+dy,dy)
graph_tx = np.ndarray((8,31),dtype=np.ndarray)
graph_ty = np.ndarray((8,41),dtype=np.ndarray)
labels=["t=0","t=0.1","t=0.5","t=1.0","t=5.0","t=10.0","t=20.0","t=40.0"]

# Simulation using ADI 
counter = 0 
c = 0 

def TDMA(A,B,n):
    for i in range(1,n):
        C =  np.divide(A[i,i-1],A[i-1,i-1])
        A[i,i] = A[i,i] - C*A[i-1,i]
        A[i,i-1] = 0  #Sub-diagonal zero
        B[i,0]= B[i,0] - C*B[i-1,0]
        
        TN = np.zeros([1,n])
        TN[0,n-1] = B[n-1,0]/A[n-1,n-1]
    for j in range(n-2,1,-1):
        TN[0,j] =  (B[j,0]-(TN[0,j+1]*A[j,j+1]))/A[j,j]
    return TN

while counter<Time+dt:
    # Implicit in x-direction
    CT=T.copy()
    for j in range(1,JMAX-1):
        A = np.zeros([IMAX,IMAX])
        B = np.zeros([IMAX,1])
        for i in range(1,IMAX-1):
            A[0,0] = 1
            A[-1,-1] = 1
            A[i,i] = 1+((alpha*dt)/(dx**2))
            A[i,i+1] = ((alpha*dt)/(2*dx**2))
            A[i,i-1] = ((alpha*dt)/(2*dx**2))
            B[0,0] = T[j,0]
            B[IMAX-1,0] = T[j,IMAX-1]
            B[i,0] = T[j,i] + ((alpha*dt)/(2*dy**2))*(T[j-1,i]-2*T[j,i]+T[j+1,i])
        T[j,:] = TDMA(A,B,IMAX)
        
    #Implicit in y-direction
    # for i in range(1,IMAX-1):
    #     A = np.zeros([JMAX,JMAX])
    #     B = np.zeros([JMAX,1])
    #     for j in range(1,JMAX-1):
    #         A[0,0] = 1 
    #         A[-1,-1] = 1 
    #         A[j,j] = 1+((alpha*dt)/(dy**2))
    #         A[j,j+1] = ((alpha*dt)/(2*dy**2))
    #         A[j,j-1] = ((alpha*dt)/(2*dy**2))
    #         B[j,0] = T[j,i] + ((alpha*dt)/(2*dx**2))*(T[j,i-1]+T[j,i]+T[j,i+1])
    #     T[:,i] = TDMA(A,B,JMAX)
        
    error = abs(CT[1:-1,1:-1].sum()-T[1:-1,1:-1].sum())
    print("Time : {:.3f} [s] Residual T = {:.3f} [C]".format(counter,error)) #prints the residual at each time step 
    map.set_array(T)
    axis.set_title("Temperature profile at time : {:.3f} [s] for dt = {:.3f} [s]".format(counter,dt))
    plt.pause(0.01)
                
    # if error<tolerance:
    #     print("converged at time : {:.3f} [s]".format(counter))
    #     q_y0 = sum(k*(T[0,:]-T[1,:])/dy)
    #     print("heat transer through y=0 plane {:6f} [W]".format(q_y0))
    #     q_ymax = sum(k*(T[-1,:]-T[-2,:])/dy)
    #     print("heat transer through y=H plane {:6f} [W]".format(q_ymax))
    #     q_x0 = sum(k*(T[:,0]-T[:,1])/dx)
    #     print("heat transer through y=H plane {:6f} [W]".format(q_x0))
    #     break
    counter+=dt #Next time step
    counter=round(counter,3) #to avoid floating point errors 


end_time = time.time()
end_cpu_time = time.process_time()
print("Total time to run simulation : {:.3f} [s] ".format(end_time-start_time))
print("Total cpu0 time : {:.3f} [s] ".format(end_cpu_time-start_cpu_time))
plt.show()