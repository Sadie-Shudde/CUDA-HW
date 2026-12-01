// Name: Sadie Shudde
// Optimizing nBody GPU code more. 
// nvcc -O3 --use_fast_math W_nBodySpeedChallenge2_Sadie_HW27.cu -o temp -lglut -lm -lGLU -lGL
//or
// nvcc -O3 --use_fast_math -arch=sm_61 W_nBodySpeedChallenge2_Sadie_HW27.cu -o temp -lglut -lm -lGLU -lGL
/*
 What to do:
 This is some lean n-body code that runs on the GPU for any number of bodies (within reason).
 It has been optimized using standard techniques like shared memory, using float4s, setting the block sizes to powers of 2, 
 and ensuring that the number of bodies is an exact multiple of the block size to reduce if statements.
 Take this code and make it run as fast as possible using any tricks you know or can find.
 Try to keep the general format the same so we can time it and compare it with others' code.
 This will be a competition. 
 You can remove all the restrictions from the blocks. We will be competing with 10,752 bodies.
 
 First place: 20 extra points on this HW
 Second place: 15 extra points on this HW
 Third place: 10 extra points on this HW

 Note: The code takes two arguments as inputs:
 1. The number of bodies to simulate.
 2. Whether to draw sub-arrangements of the bodies during the simulation (1), or only the first and last arrangements (0).
 
 Use this code (before your changes) as the baseline code to check your nbody speedup.
*/

/*
 Purpose:
 To go beyond the basic speedup tricks to try and find new ways to make the code go faster.
*/

/*
 What was done to the first speed challenge code:
 Check to see if the block size was a power of 2.
 Checked to see if N could be divided evenly by the block size.
 Checked to see if 256 < N < 262,144.
 Used float4s inplace of float3s.
 Used shared memory in the force kernal.
*/

/*
 Explain what you did to fix the code:
 
 1. Removed the power of 2 checks 
 2. N is small so SPLIT threads now share each body's loop over the other bodies. This gives SPLIT times more threads and more blocks so the GPU stays busy
 3. Each block loads a tile of BX. SPLIT positions into shared memory. Each thread works on its own slive so all threads warp read the samee tile entry
 4. The SPLIT partial force sums for each body are added up through shared memory at the end
 5. Fused getForces and moveBodiees into one kernel so the launch times is cut in half and removed array traffic
 6. Double buffered the positions so one block cant move a body another block is still reading
 7. Changed positions to float4 so each position is one aligned 16 byte load
 8. Used __launch_bounds__ and unroll of 16 on the inner loop
 9. Used cuda fast math in compilation
 
 
 ALSO EZRA WON DANCING WITH THE STARS!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
 
 His leg came off in the free style and he recovered so well!!!! It was amazing 10 out of 10
 https://www.youtube.com/watch?v=328beFwwY-0
*/

// Include files
#include <GL/glut.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

// Defines
#define BX 64 //Bodies per block keeping it a multiple of 32
#define SPLIT 4 //Threads sharing the work for each body
#define TILE (BX*SPLIT) // Bodies loaded into shared memory at a time N must be a multiple of this
#define PI 3.14159265359
#define DRAW_RATE 10

// This is to create a Lennard-Jones type function G/(r^p) - H(r^q). (p < q) p has to be less than q.
// In this code we will keep it a p = 2 and q = 4 problem. The diameter of a body is found using the general
// case so it will be more robust but in the code leaving it as a set 2, 4 problem make the coding much easier.
#define G 10.0f
#define H 10.0f
#define LJP  2.0
#define LJQ  4.0

#define DT 0.0001
#define RUN_TIME 1.0

// Globals
int N, DrawFlag;
float4 *P; // Positions as float4 so each load is one aligned 16 byte read
float3 *V, *F;
float *M; 
float4 *PGPU, *PGPU2; //Two positions buffers the kernel reads one and writes the other
float3 *VGPU, *FGPU;
float *MGPU;
float GlobeRadius, Diameter, Radius;
float Damp;
dim3 BlockSize;
dim3 GridSize;
float GMij, HMij, MassRecip; //Precomputed constants only works because every body has the same mass

// Function prototypes
void cudaErrorCheck(const char *, int);
void keyPressed(unsigned char, int, int);
long elaspedTime(struct timeval, struct timeval);
void drawPicture();
void timer();
void setup();
__global__ void nBodyStep(const float4*, float4*, float3*, float, float, float, float, float, float, int);
void nBody();
int main(int, char**);

void cudaErrorCheck(const char *file, int line)
{
	cudaError_t  error;
	error = cudaGetLastError();

	if(error != cudaSuccess)
	{
		printf("\n CUDA ERROR: message = %s, File = %s, Line = %d\n", cudaGetErrorString(error), file, line);
		exit(0);
	}
}

void keyPressed(unsigned char key, int x, int y)
{
	if(key == 's')
	{
		printf("\n The simulation is running.\n");
		timer();
	}
	
	if(key == 'q')
	{
		exit(0);
	}
}

// Calculating elasped time.
long elaspedTime(struct timeval start, struct timeval end)
{
	// tv_sec = number of seconds past the Unix epoch 01/01/1970
	// tv_usec = number of microseconds past the current second.
	
	long startTime = start.tv_sec * 1000000 + start.tv_usec; // In microseconds.
	long endTime = end.tv_sec * 1000000 + end.tv_usec; // In microseconds

	// Returning the total time elasped in microseconds
	return endTime - startTime;
}

void drawPicture()
{
	int i;
	
	glClear(GL_COLOR_BUFFER_BIT);
	glClear(GL_DEPTH_BUFFER_BIT);
	
	cudaMemcpy(P, PGPU, N*sizeof(float4), cudaMemcpyDeviceToHost);
	cudaErrorCheck(__FILE__, __LINE__);
	
	glColor3d(1.0,1.0,0.5);
	for(i=0; i<N; i++)
	{
		glPushMatrix();
		glTranslatef(P[i].x, P[i].y, P[i].z);
		glutSolidSphere(Radius,20,20);
		glPopMatrix();
	}
	
	glutSwapBuffers();
}

void timer()
{	
	timeval start, end;
	long computeTime;
	
	drawPicture();
	gettimeofday(&start, NULL);
    		nBody();
    		cudaDeviceSynchronize();
		cudaErrorCheck(__FILE__, __LINE__);
    	gettimeofday(&end, NULL);
    	drawPicture();
    	
	computeTime = elaspedTime(start, end);
	printf("\n The compute time was %ld microseconds.\n\n", computeTime);
}

void setup()
{
    float randomAngle1, randomAngle2, randomRadius;
    float d, dx, dy, dz;
    int test;
    
    BlockSize.x = BX;
	BlockSize.y = SPLIT;
	BlockSize.z = 1;
	
	GridSize.x = N/BX; //N is a multiple of TILE so this divides evenly
	GridSize.y = 1;
	GridSize.z = 1;
	
    Damp = 0.5;
    	
   	M = (float*)malloc(N*sizeof(float));
   	P = (float4*)malloc(N*sizeof(float4));
   	V = (float3*)malloc(N*sizeof(float3));
   	F = (float3*)malloc(N*sizeof(float3));
    	
    cudaMalloc(&MGPU,N*sizeof(float));
	cudaErrorCheck(__FILE__, __LINE__);
	cudaMalloc(&PGPU,N*sizeof(float4));
	cudaErrorCheck(__FILE__, __LINE__);
	cudaMalloc(&PGPU2,N*sizeof(float4));
	cudaErrorCheck(__FILE__, __LINE__);
	cudaMalloc(&VGPU,N*sizeof(float3));
	cudaErrorCheck(__FILE__, __LINE__);
	cudaMalloc(&FGPU,N*sizeof(float3));
	cudaErrorCheck(__FILE__, __LINE__);
    	
	Diameter = pow(H/G, 1.0/(LJQ - LJP)); // This is the value where the force is zero for the L-J type force.
	Radius = Diameter/2.0;
	
	// Using the radius of a body and a 68% packing ratio to find the radius of a global sphere that should hold all the bodies.
	// Then we double this radius just so we can get all the bodies setup with no problems. 
	float totalVolume = float(N)*(4.0/3.0)*PI*Radius*Radius*Radius;
	totalVolume /= 0.68;
	float totalRadius = pow(3.0*totalVolume/(4.0*PI), 1.0/3.0);
	GlobeRadius = 2.0*totalRadius;
	
	// Randomly setting these bodies in the glaobal sphere and setting the initial velosity, inotial force, and mass.
	for(int i = 0; i < N; i++)
	{
		test = 0;
		while(test == 0)
		{
			// Get random position.
			randomAngle1 = ((float)rand()/(float)RAND_MAX)*2.0*PI;
			randomAngle2 = ((float)rand()/(float)RAND_MAX)*PI;
			randomRadius = ((float)rand()/(float)RAND_MAX)*GlobeRadius;
			P[i].x = randomRadius*cos(randomAngle1)*sin(randomAngle2);
			P[i].y = randomRadius*sin(randomAngle1)*sin(randomAngle2);
			P[i].z = randomRadius*cos(randomAngle2);
			
			// Making sure the balls centers are at least a diameter apart.
			// If they are not throw these positions away and try again.
			test = 1;
			for(int j = 0; j < i; j++)
			{
				dx = P[i].x-P[j].x;
				dy = P[i].y-P[j].y;
				dz = P[i].z-P[j].z;
				d = sqrt(dx*dx + dy*dy + dz*dz);
				if(d < Diameter)
				{
					test = 0;
					break;
				}
			}
		}
	
		V[i].x = 0.0;
		P[i].w = 0.0f; //Unused padding
		V[i].y = 0.0;
		V[i].z = 0.0;
		
		F[i].x = 0.0;
		F[i].y = 0.0;
		F[i].z = 0.0;
		
		M[i] = 1.0;
	}
	
	//Every mass is 1.0 so these are the same
	GMij = G*1.0f*1.0f;
	HMij = H*1.0f*1.0f;
	MassRecip = 1.0f/1.0f;
	
	
	cudaMemcpyAsync(PGPU, P, N*sizeof(float4), cudaMemcpyHostToDevice);
	cudaErrorCheck(__FILE__, __LINE__);
	cudaMemcpyAsync(VGPU, V, N*sizeof(float3), cudaMemcpyHostToDevice);
	cudaErrorCheck(__FILE__, __LINE__);
	cudaMemcpyAsync(FGPU, F, N*sizeof(float3), cudaMemcpyHostToDevice);
	cudaErrorCheck(__FILE__, __LINE__);
	cudaMemcpyAsync(MGPU, M, N*sizeof(float), cudaMemcpyHostToDevice);
	cudaErrorCheck(__FILE__, __LINE__);
	
	printf("\n To start timing type s.\n");
}

// Fused kernel: forces and the move in one launch. A block handles BX bodies and SPLIT threads share each body's
// loop over all the other bodies. Positions are read from pIN and written to pOut so no block can move a body while another block is still reading in
__global__ void __launch_bounds__(BX*SPLIT)
nBodyStep(const float4 *__restrict__ pIn, float4* __restrict__ pOut, float3* __restrict__ v, float gm, float hm, float massRecip, float damp, float dt, float t, int n)
{
	__shared__ float4 tile[TILE]; //One tile of positions shared by the whole block
	__shared__ float3 partial[SPLIT][BX]; //Each slice's partial force, added up at the end
	
	int tx = threadIdx.x; //Which body in this block
	int ty = threadIdx.y; //Which slice of each tile this thread handles
	int i = blockIdx.x*BX+tx; //Global body number
	
	float4 myP = pIn[i]; //This body's position stays iun registers
	float ax = 0.0f, ay = 0.0f, az = 0.0f;
	
	for(int base = 0; base < n; base += TILE)
	{
		//All BX*SPLIT threads load one body each, which fills the whole tile
		tile[ty*BX+tx] = pIn[base+ty*BX + tx];
		__syncthreads(); 
		
		//This thread only handles its own slice (BX bodies) of the tile. Every thread in a warp has the same ty
		//so they all read the same tile entry at once, which is a broadcast with no blank conflicts
		#pragma unroll 16
		for(int j = 0; j < BX; j++)
		{
			float4 q = tile[ty*BX+j];
			float dx = q.x-myP.x;
			float dy = q.y-myP.y;
			float dz = q.z-myP.z;
			
			//The tiny 1e-6 makes a body's pull on itself zero ao no i != j needed 
			float rinv = rsqrtf(dx*dx+dy*dy+dz*dz+1e-6f);
			float r2inv = rinv*rinv;
			float s = (gm-hm*r2inv)*r2inv*rinv; //Same force as the Lenard Jones formula
			
			ax += s*dx;
			ay += s*dy;
			az += s*dz;
		}
		__syncthreads();//Last time of the semester say it with me EQUALITY!!!!!!!!!!
	}
	//Combine the SPLIT partial sums for each body
	partial[ty][tx] = make_float3(ax, ay, az);
	__syncthreads();//Well now its really the last time of the semester say it with me EQUALITY!!!!!!!!!!
	
	if(ty == 0)//One thread per body finishes the job
	{
		float fx = partial[0][tx].x;
		float fy = partial[0][tx].y;
		float fz = partial[0][tx].z;
		for(int s = 1; s< SPLIT; s++)
		{
			fx += partial[s][tx].x;
			fy += partial[s][tx].y;
			fz += partial[s][tx].z;
		}
		float k = (t==0.0f) ? 0.5f*dt : dt; //Half step for the velocity on the very first step
		
		float3 vi = v[i];
		
		vi.x += ((fx-damp*vi.x)*massRecip)*k;
		vi.y += ((fy-damp*vi.y)*massRecip)*k;
		vi.z += ((fz-damp*vi.z)*massRecip)*k;
		v[i] = vi;
		
		pOut[i] = make_float4(myP.x+vi.x*dt, myP.y+vi.y*dt, myP.z+vi.z*dt, 0.0f);
	}
}


void nBody()
{
	int    drawCount = 0; 
	float  t = 0.0;
	float dt = 0.0001;

	while(t < RUN_TIME)
	{
		nBodyStep<<<GridSize, BlockSize>>>(PGPU, PGPU2, VGPU, GMij, HMij, MassRecip, Damp, dt, t, N);
		cudaErrorCheck(__FILE__, __LINE__);
		
		//Swap the buffers so PGU always hols the neset positions
		float4 *temp = PGPU;
		PGPU = PGPU2;
		PGPU2 = temp;
		
		if(drawCount == DRAW_RATE) 
		{
			if(DrawFlag) 
			{	
				drawPicture();
			}
			drawCount = 0;
		}
		
		t += dt;
		drawCount++;
	}
}

int main(int argc, char** argv)
{
	if( argc < 3)
	{
		printf("\n You need to enter the number of bodies (an int)"); 
		printf("\n and if you want to draw the bodies as they move (1 draw, 0 don't draw),");
		printf("\n on the comand line.\n"); 
		exit(0);
	}
	else
	{
		N = atoi(argv[1]);
		DrawFlag = atoi(argv[2]);
	}
	
	setup();
	
	int XWindowSize = 1000;
	int YWindowSize = 1000;
	
	glutInit(&argc,argv);
	glutInitDisplayMode(GLUT_DOUBLE | GLUT_DEPTH | GLUT_RGB);
	glutInitWindowSize(XWindowSize,YWindowSize);
	glutInitWindowPosition(0,0);
	glutCreateWindow("nBody Test");
	GLfloat light_position[] = {1.0, 1.0, 1.0, 0.0};
	GLfloat light_ambient[]  = {0.0, 0.0, 0.0, 1.0};
	GLfloat light_diffuse[]  = {1.0, 1.0, 1.0, 1.0};
	GLfloat light_specular[] = {1.0, 1.0, 1.0, 1.0};
	GLfloat lmodel_ambient[] = {0.2, 0.2, 0.2, 1.0};
	GLfloat mat_specular[]   = {1.0, 1.0, 1.0, 1.0};
	GLfloat mat_shininess[]  = {10.0};
	glClearColor(0.0, 0.0, 0.0, 0.0);
	glShadeModel(GL_SMOOTH);
	glColorMaterial(GL_FRONT, GL_AMBIENT_AND_DIFFUSE);
	glLightfv(GL_LIGHT0, GL_POSITION, light_position);
	glLightfv(GL_LIGHT0, GL_AMBIENT, light_ambient);
	glLightfv(GL_LIGHT0, GL_DIFFUSE, light_diffuse);
	glLightfv(GL_LIGHT0, GL_SPECULAR, light_specular);
	glLightModelfv(GL_LIGHT_MODEL_AMBIENT, lmodel_ambient);
	glMaterialfv(GL_FRONT, GL_SPECULAR, mat_specular);
	glMaterialfv(GL_FRONT, GL_SHININESS, mat_shininess);
	glEnable(GL_LIGHTING);
	glEnable(GL_LIGHT0);
	glEnable(GL_COLOR_MATERIAL);
	glEnable(GL_DEPTH_TEST);
	glutKeyboardFunc(keyPressed);
	glutDisplayFunc(drawPicture);
	
	float4 eye = {0.0f, 0.0f, 2.0f*GlobeRadius};
	float near = 0.2;
	float far = 5.0*GlobeRadius;
	
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	glFrustum(-0.2, 0.2, -0.2, 0.2, near, far);
	glMatrixMode(GL_MODELVIEW);
	glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
	gluLookAt(eye.x, eye.y, eye.z, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0);
	
	glutMainLoop();
	return 0;
}





