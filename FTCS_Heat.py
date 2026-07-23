import numpy as np 
import matplotlib.pyplot as plt
import time 
start_time = time.time()
start_cpu_time = time.process_time()

# Parameters
k = 380 #W/m.C
alpha = 11.234*10**(-5) #m^2/s
L = 0.3 #m 
H = 0.4 #m
Time = 40 #s

# Simulation Parameters
IMAX = 31 #No. of Grid points in x direction
JMAX = 41 #No. of Grid points in y direction
dx = L/(IMAX-1) 
dy = H/(JMAX-1)
dt = 0.5 #s
tolerance =  0.01 #C

# Allocate Temperature
T = np.zeros([IMAX,JMAX],dtype="float")
# print(T.shape)

# Initial Condition
T[0,:] = 0 
T[-1,:] = 0
T[:,0] = 40 #C
T[:,-1] = 10 

# Visualising Temperature
fig = plt.figure(figsize=(12,12))
axis = fig.add_subplot(1,1,1)
map = plt.pcolormesh(np.ndarray.transpose(T),cmap='jet',vmax=40,vmin=0)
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

#simulation using FTCS discreatization

counter = 0 
c=0
while counter<Time+dt: #enter at a particular time
    CT = T.copy() #stores the temp profile of previous time step T is the new 
    
    if counter in timeplot:
        graph_tx[c,:]=T[:,19]
        graph_ty[c,:]=T[14,:]
        c+=1
        
    for i in range(1,IMAX-1):
        for j in range(1,JMAX-1):
            T[i,j] = CT[i,j] + alpha*dt*(((CT[i+1,j] + CT[i-1,j] - 2*CT[i,j]) /dx**2) + ((CT[i,j+1] + CT[i,j-1] - 2*CT[i,j]) /dy**2))
    error = abs(CT[1:-1,1:-1].sum()-T[1:-1,1:-1].sum())
    print("Time : {:.3f} [s] Residual T = {:.3f} [C]".format(counter,error)) #prints the residual at each time step 
    map.set_array(np.ndarray.transpose(T))
    axis.set_title("Temperature profile at time : {:.3f} [s] for dt = {:.3f} [s]".format(counter,dt))
    plt.pause(0.01)
                
    if error<tolerance:
        print("converged at time : {:.3f} [s]".format(counter))
        q_y0 = sum(k*(T[:,0]-T[:,1])/dy)
        print("heat transer through y=0 plane {:6f} [W]".format(q_y0))
        q_ymax = sum(k*(T[:,-1]-T[:,-2])/dy)
        print("heat transer through y=H plane {:6f} [W]".format(q_ymax))
        q_x0 = sum(k*(T[0,:]-T[1,:])/dx)
        print("heat transer through y=H plane {:6f} [W]".format(q_x0))
        break
    
    #Stopping Criteria
    # if error>10**6:
    #     break                
    counter+=dt #Next time step
    counter=round(counter,3) #to avoid floating point errors   
#post-processing 
fig1 = plt.figure(figsize=(12,12))
axis1 = fig1.add_subplot(1,1,1)

for i in range(0,len(graph_tx)):
    axis1.plot(x_axis,graph_tx[i])
    axis1.set_xlabel("X")
    axis1.set_ylabel("Temperature")
    axis1.set_title("Temperature Profile at Y = 0.2 Plane")
    axis1.legend(labels=labels[0:c])
    
fig2 = plt.figure(figsize=(12,12))
axis2 = fig2.add_subplot(1,1,1)
for i in range(0,len(graph_ty)):
    axis2.plot(graph_ty[i],y_axis)
    axis2.set_xlabel("Temperature")
    axis2.set_ylabel("Y")
    axis2.set_title("Temperature Profile at X = 0.15 Plane ")
    axis2.legend(labels=labels[0:c])


end_time = time.time()
end_cpu_time = time.process_time()
print("Total time to run simulation : {:.3f} [s] ".format(end_time-start_time))
print("Total cpu0 time : {:.3f} [s] ".format(end_cpu_time-start_cpu_time))
plt.show()


