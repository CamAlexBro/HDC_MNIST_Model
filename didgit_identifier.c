#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define NUM_VECTORS 784		// Number of Vectors is 28 x 28 because of the pixle size of the mnist pictures
#define NUM_PIX NUM_VECTORS // Number of pixles is 28 x 28 because of the size of the mnist pictures
#define HV_DIM 1024			// This is just the size of the Hypervectors
#define GRAY_TOT 256 		// Highest value possible for a grayscale pixel
#define BUFFER_SIZE 8192	// Stores the size allocated to the inputs from the csv files
#define AMOUNT_OF_DIDGITS 60000 // Amount of didgets parced
#define AMOUNT_FOR_TESTING 10000

// Relating Hypervectors
int** training_hypervectors(int**);
int* hv_and(int*, int*);
int* hv_xnor(int*, int*);
int get_label_of_max(double*);
double cos_comp(int*, int*);
// Vector Opperations
int* compress_hypervector(int*);
int* combine_vectors(int**, int**);
float get_average(int*, int);
double get_standard_deviation(float*, int);
// Initial Data Parcing (Gathering Arrays/Vectors)
int* mnist_to_array(char*);
int** make_basis_vectors();
int** make_color_vectors(int*);
// Printing Functions
void print_hypervector(int*);
void print_vectors(int**);
void print_mnist(int, int);
// Memory Management (Make and Free 2D Arrays)
int** make_2D_int_vectors(int, int);
void destroyArray(int**);

/*	How to make a new commit:
* enter into project folder in terminal
* 'git add .'
* 'git commit -m "Describe your changes here"'
* 'git push'
*/

int main(){
	clock_t start = clock();
	printf("\n");

	int** basis_vectors = make_basis_vectors();
	if(!basis_vectors) return 1;
	int** trained_hypervectors = training_hypervectors(basis_vectors);
	if(!trained_hypervectors) return 1;

	clock_t start_a = clock();
	printf("\n");

	FILE* fp = fopen("CSV_Files/mnist_train.csv", "r");
	if(!fp) {
		printf("Can't open file\n");
		return 1;
	}
	char buffer[BUFFER_SIZE];
	int count = 0;

	int** hypervector_list = make_2D_int_vectors(AMOUNT_FOR_TESTING, HV_DIM);
	int* label_list = calloc(AMOUNT_FOR_TESTING, sizeof(int));

	while(count < AMOUNT_FOR_TESTING && fgets (buffer, sizeof(buffer), fp)){
		int* mnist_nums = mnist_to_array(buffer);
		if(!mnist_nums) break;

		label_list[count] = mnist_nums[0];
		// for(int i = 0; i < NUM_PIX + 1; i++){
		// 	//print_mnist(mnist_nums[i], i);
		// } 
		int** color_vectors = make_color_vectors(mnist_nums);
		// print_vectors(color_vectors);
		int* hypervector = combine_vectors(basis_vectors, color_vectors);
		// print_hypervector(hypervector);
		int* compressed_hypervector = compress_hypervector(hypervector);
		// print_hypervector(hypervector);

		for(int i = 0; i < HV_DIM; i ++){
			hypervector_list[count][i] = compressed_hypervector[i];
		}

		free(compressed_hypervector);
		free(hypervector);
		destroyArray(color_vectors);
		free(mnist_nums);
		count++;
	}

	int hit_count = 0;
	for(int i = 0; i < AMOUNT_FOR_TESTING; i++){
		double* cos_comp_list = calloc(10, sizeof(double));
		for(int j = 0; j < 10; j ++){
			// printf("R_HV[%d] cos_comp HV[%d] = %f\n", j, i, cos_comp(reference_hypervectors[j], hypervector_list[i]));
			cos_comp_list[j] = cos_comp(trained_hypervectors[j], hypervector_list[i]);
		}
 		int label = get_label_of_max(cos_comp_list);
 		if(label == label_list[i]) hit_count++;
 		else{
 			int* new_hypervector = hv_xnor(trained_hypervectors[label_list[i]], hypervector_list[i]);
 			for(int j = 0; j < HV_DIM; j++){
 				trained_hypervectors[label_list[i]][j] = new_hypervector[j];
 			}
 			free(new_hypervector);
 		}
 		free(cos_comp_list);
	}
	double hit_rate = (double)hit_count / (double)AMOUNT_FOR_TESTING;
	printf("Tested %d Entries\n", AMOUNT_FOR_TESTING);
	printf("Accuracy: %f\n", hit_rate);


	destroyArray(basis_vectors);
	destroyArray(trained_hypervectors);
	destroyArray(hypervector_list);
	free(label_list);
	clock_t end = clock();

	int time_taken = ((end - start_a)) / CLOCKS_PER_SEC;
	printf("Testing Execute Time: %d:%d\n", time_taken/60, time_taken % 60);
	time_taken = ((end - start)) / CLOCKS_PER_SEC;
	printf("\nTotal Execute Time: %d:%d\n", time_taken/60, time_taken % 60);

	return 0;
}

// Relating Hypervectors----------------------------------------------------------------------------------------------------------------------

/*
* Used to be main()
*
*
*
*/
int** training_hypervectors(int** basis_vectors){
	clock_t start = clock();
	printf("\n");
	if(!basis_vectors) return NULL;

	// This section Creates 2 Lists, Hypervectors and Labels, the index of each correspond to the other
	//----------------------------------------------------------------------------------------------------------------------------------------

	FILE* fp = fopen("CSV_Files/mnist_train.csv", "r");
	if(!fp) {
		printf("Can't open file\n");
		return NULL;
	}

	// print_vectors(basis_vectors);

	char buffer[BUFFER_SIZE];
	int count = 0;

	int** hypervector_list = make_2D_int_vectors(AMOUNT_OF_DIDGITS, HV_DIM);
	int* label_list = calloc(AMOUNT_OF_DIDGITS, sizeof(int));

	while(count < AMOUNT_OF_DIDGITS && fgets (buffer, sizeof(buffer), fp)){
		int* mnist_nums = mnist_to_array(buffer);
		if(!mnist_nums) break;

		label_list[count] = mnist_nums[0];
		// for(int i = 0; i < NUM_PIX + 1; i++){
		// 	//print_mnist(mnist_nums[i], i);
		// } 

		int** color_vectors = make_color_vectors(mnist_nums);
		// print_vectors(color_vectors);
		int* hypervector = combine_vectors(basis_vectors, color_vectors);
		// print_hypervector(hypervector);
		int* compressed_hypervector = compress_hypervector(hypervector);
		// print_hypervector(hypervector);

		for(int i = 0; i < HV_DIM; i ++){
			hypervector_list[count][i] = compressed_hypervector[i];
		}

		free(hypervector);
		destroyArray(color_vectors);
		free(mnist_nums);
		count++;
	}

	// This section is the training of the model, relating the hypervectors
	//----------------------------------------------------------------------------------------------------------------------------------------

	int init_labels[] = {0,1,2,3,4,5,6,7,8,9};
	int** reference_hypervectors = make_2D_int_vectors(10, HV_DIM);

 	for(int i = 0; i < AMOUNT_OF_DIDGITS; i++){
 		int label = label_list[i];
 		if(init_labels[label] != -1){
 			init_labels[label] = -1;
 			for(int j = 0; j < HV_DIM; j++){
 				reference_hypervectors[label][j] = hypervector_list[i][j];
 			}
 		}else{
 			label = label_list[i];
 			int* new_hypervector = hv_xnor(reference_hypervectors[label], hypervector_list[i]);
 			for(int j = 0; j < HV_DIM; j++){
 				reference_hypervectors[label][j] = new_hypervector[j];
 			}
 			free(new_hypervector);
 		}
 	}

 	// printf("Trained Hypervectors\n");
 	// for(int i = 0; i < 10; i++){
 	// 	printf("Label: %d\n", i);
 	// 	print_hypervector(reference_hypervectors[i]);
 	// }

 	// This section just closes up shop
	//----------------------------------------------------------------------------------------------------------------------------------------
	
	fclose(fp);
	free(label_list);
	destroyArray(hypervector_list);

	printf("Trained %d Entries\n", AMOUNT_OF_DIDGITS);
	clock_t end = clock();
	int time_taken = ((end - start)) / CLOCKS_PER_SEC;
	printf("Training Execute Time: %d:%d\n", time_taken/60, time_taken % 60);

	return reference_hypervectors;
}

/*
* Takes two binary HVs and returns the bitwise AND Hypervector 
* input: two binary hypervectors
* output: one binary hypervector
*/
int* hv_and(int* hv_a, int* hv_b){
	if(!hv_a || !hv_b) return NULL;

	int* a_and_b = calloc(HV_DIM, sizeof(int));
	if(!a_and_b){
		free(a_and_b);
		return NULL;
	}

	for(int i = 0; i < HV_DIM; i++){
		a_and_b[i] = hv_a[i] * hv_b[i];
	}

	return a_and_b;
}

/*
* Takes two binary HVs and returns the bitwise XNOR Hypervector 
* input: two binary hypervectors
* output: one binary hypervector
*/
int* hv_xnor(int* hv_a, int* hv_b){
	if(!hv_a || !hv_b) return NULL;

	int* a_xnor_b = calloc(HV_DIM, sizeof(int));
	if(!a_xnor_b){
		free(a_xnor_b);
		return NULL;
	}

	for(int i = 0; i < HV_DIM; i++){
		if(hv_a[i] == hv_b[i]) a_xnor_b[i] = 1;
		else a_xnor_b[i] = 0;
	}

	return a_xnor_b;
}

/*
* takes a list of cosine simularity values of a single hypervector by each reference hypervector and returns the index of the greatest value
* input: an array of double values that correspond to the cosine comparison values between a single hv and the 10 reference values 
* output: the index of the greatest value from the inputted list
*/
int get_label_of_max(double* arr){
	int index = 0;
	for(int i = 0; i < 10; i++){
		if(arr[i] > arr[index]) index = i;
	}
	return index;
}

/*
* cosine comparison is the way to relate the hyper vectors
* results range from -1 to 1:
*	if 1, vectors are paralell and in the same direction
*	if 0, vectors are orthagonal/unaligned
*	if -1, vectors are paralell and in oposite directions
* input: two integer vectors, and the dimension of those vectors
*/
double cos_comp(int* a, int* b){
	if(!a || !b) return 0.0;

	int sum_a = 0;
	int sum_b = 0;
	int dot = 0;
	for(int i = 0; i < HV_DIM; i++){
		sum_a += a[i];
		sum_b += b[i];
		dot += a[i] * b[i];
	} 
	double denominator = (sqrt(sum_a) * sqrt(sum_b));
	if(denominator == 0) return 0.0;
	double value = dot / denominator;	// (a dot b)/(||a||*||b||)
	return value;
}

// Making Hypervectors------------------------------------------------------------------------------------------------------------------------

/*
* takes every value in a hypervector and if it is greater than a given threshold (AMOUNT_OF_DIDGITS / 2) it is set to 1, otherwise, 0
* input: unbounded, raw hypervector. Values from 0-784 
* output: hypervector compressed to binary values
*/
int* compress_hypervector(int* hypervector){
	if(!hypervector) return NULL;

	int threshold = NUM_VECTORS / 2;
	int* compressed_hv = calloc(HV_DIM, sizeof(int));
	if(!compressed_hv) {
		free(compressed_hv);
		return NULL;
	}
	for(int i = 0; i < HV_DIM; i++){
		if(hypervector[i] > threshold) compressed_hv[i] = 1;
		else compressed_hv[i] = 0;
	}

	return compressed_hv;
}

/*
* combines the basis and color vectors into one hypervector, this is the hypervector used for comparison 
* the hypervector is the sum of the basis vector and-ed with the color vector
* hypervector is non-binary, and tolerances have not been applied
* input: set of basis vectors (fixed), and the set of color vectors (per-number)
* output: hypervector for the inputted mnist number
*/
int* combine_vectors(int** basis, int** colors){
	if (!basis || !colors) return NULL;

	int** vector_pts = make_2D_int_vectors(NUM_VECTORS, HV_DIM);
	if (!vector_pts) return NULL;

	int* new_vector = calloc(HV_DIM, sizeof(int));	// Allocates space for new hypervector
	if(!new_vector){
		destroyArray(vector_pts);
		return NULL;
	}

	for(int i = 0; i < NUM_VECTORS; i++){
		for(int j = 0; j < HV_DIM; j++) {
			if(basis[i][j] == colors[i][j]) vector_pts[i][j] = 1;
			else vector_pts[i][j] = 0;
			// XNORs the basis and color values from the two vectors, making a set of combined vectors
			// Not the hypervector
		}
	}

	int sum = 0;
	for(int j = 0; j < HV_DIM; j++){
		sum = 0;
		for(int i = 0; i < NUM_VECTORS; i++) {
			sum += vector_pts[i][j];	// sum becomes the sum of all of the values in n position of the set of vectors, n increments
		}
		new_vector[j] = sum;	// set each position of new_vector to sum
	}
	destroyArray(vector_pts);
	return new_vector;	// returns the hypervector without the label, first reference of hypervector in project
}

/*
* averages all of the values of a given hypervector
* input: int array that is the unbounded hypervector
* output: float value that is the sum of the HV values / HV_DIM
*/
float get_average(int* hypervector, int hv_len){
	if(!hypervector) return 0.0;

	int sum = 0;
	for(int i = 0; i < hv_len; i++){
		sum += hypervector[i];
	}
	return ((float)sum/(float)hv_len);
}

/*
* returns the standard deviation of the average values of all unbounded hypervectors
* input: the float array that is the average values of AMOUNT_OF_DIDGITS hypervectors and the AMOUNT_OF_DIDGITS
* output:
*               _______________________
*              /  1     N
*     sigma = /  --- * SUM (x_i - mu)^2
*            V    N    i=1
*
* 	Where:
*    sigma = population standard deviation
*  	 N     = AMOUNT_OF_DIDGITS
*  	 x_i   = each individual average value
*  	 mu    = population mean (SUM(avgs) / N)
*/
double get_standard_deviation(float* avgs, int arr_len){
	if(!avgs || arr_len <= 0) return 0.0;

	double mean = 0;
	double sum = 0;

	for (int i = 0; i < arr_len; i++){
		sum += avgs[i];
	}
	mean = sum / (float)arr_len;

	sum = 0;
	for (int i = 0; i < arr_len; i++){
		sum += pow(avgs[i] - mean, 2);
	}

	return sqrt(sum / arr_len);
}

// Initial Data Parsing----------------------------------------------------------------------------------------

/*
* takes the mnist data from a single line of the selected csv file and converts it to an array of integers
* input: array of chars that is 784 integers as chars, each corresponding to a new hand written didget
* output: a list of integers that is simply the data from the buffer as ints without the commas
*/
int* mnist_to_array(char* buffer){
	if(!buffer) return NULL;
	int* mnist_array = calloc(NUM_PIX + 1, sizeof(int)); // allocates room for 28*28 ints

	char* value = strtok(buffer, ",\n\r"); // tokenizes data in buffer by comma	
	int count = 0;
	while(value && count <= NUM_PIX){
		int num = atoi(value);	// converts char tokens to int 
		mnist_array[count] = num; // for any values that are not the identifier, add num to array
		count++;
		value = strtok(NULL, ",\n\r");	// resets value to take up next token in the buffer
	}
	return mnist_array;
}

/*
* reads the basis vector csv file from the python folder
* the HVs are generated by scrambling a list of 1024 values: 512 1s and 512 0s
* it then allocates space for 784 vectors each with 1024 intagers
* it then pulls the data from the csv file, converts it to integers, then adds it to the arrays
* input: void
* output: multi-dimensional array with all base hypervectors
*/
int** make_basis_vectors(){
	FILE* fp = fopen("CSV_Files/Basis_Hypervectors.csv", "r"); 	// fp points to path

	if(!fp) {
		printf("Can't open file\n");
		return NULL;	// if fp fails, returns NULL for int** and pauses function
	}

	int** basis_vectors = make_2D_int_vectors(NUM_PIX, HV_DIM);

	if(!basis_vectors){
		fclose(fp);
		return NULL;
	}

	char buffer[BUFFER_SIZE];	// allocates a large block of space for the data in each line of the csv file 
	int row_num = 0;
	while(row_num < NUM_VECTORS && fgets(buffer, sizeof(buffer), fp)){
		char* value = strtok(buffer, ",\n\r");	// Tokenizes buffer into a list of chars
		int col_num = 0;
		while(value && col_num < HV_DIM){
			basis_vectors[row_num][col_num] = atoi(value);	// converts value to int and adds is it to its respective vector
			col_num++;	
			value = strtok(NULL, ",\n\r");	// Resets value to NULL to let next value in buffer into value
		}

		row_num++;
	}
	

	fclose(fp);				// closes "python/Basis_Hypervectors.csv"
	return basis_vectors;	// returns double pointer 
}

/*
* set up similarly to the basis_hypervectors function, just based on mnist data
* creates 784 arrays with size 1024, where there are 4 times the grayscale value of each mnist pixel of 1s and the rest 0s
* input: array with every grayscale value in an mnist picture
* output: multi-dimensional array with all color vectors
*/
int** make_color_vectors(int* mnist_array){
	if (!mnist_array) return NULL;

	int** color_vectors = make_2D_int_vectors(NUM_VECTORS, HV_DIM);
	if (!color_vectors) return NULL;

	for(int i = 0; i < NUM_PIX; i++){
		int color_val = mnist_array[i + 1];	// The color vectors will be populated with 1s and 0s
		if (color_val < 0) color_val = 0;
		if (color_val >= GRAY_TOT) color_val = GRAY_TOT - 1;

		color_val = color_val * (HV_DIM / GRAY_TOT);
		if (color_val > HV_DIM) color_val = HV_DIM;
		for(int j = 0; j < color_val; j++){	
			color_vectors[i][j] = 1;	// itterates through the color arrays flipping the bits to high, only n times where n = grayscale value
		}
	}
	return color_vectors;
}

// Print Functions-----------------------------------------------------------------------------------------------

/*
* prints the hypervector enterd
* input: the hypervector
* output: none, just printing
*/
void print_hypervector(int* hypervector){
	if(!hypervector) return;

	for(int i = 1; i <= HV_DIM; i++){
		printf("%4d:%3d | ", i, hypervector[i - 1]);
		if (i % 8 == 0) printf("\n");
	}
}

/*
* prints the total number of high (1) values in each hypervector
* input: every single HV as a multi-dimensional array of integers
* output: nothing returned, but stuff is printed
*/
void print_vectors(int** arr){
	for(int row_num = 0; row_num < NUM_VECTORS; row_num++){
		int sum = 0;
		for(int col_num = 0; col_num < HV_DIM; col_num++){
			sum += arr[row_num][col_num];	// adds up all high values
		}
		printf("%d: %d\n", row_num, sum);
	}
}

/*
* prints each inputted number from the mnist arrays under the following rules:
*	1. Print the label of the array (first item) when the colum number is 0
* 	2. if the value is 0, print a '-', else, print a '8'
* 	3. when 28 values are printed, start a new line
* this will make it to where it paints the hand written didgets 
* input: a value from the mnist array, and the position of the value in that array
* output: nothing returned, but stuff is printed
*/
void print_mnist(int num, int count){
	if (count == 0) printf("Label %d\n", num);	// if col_count = 0, print the headder
	else if (num == 0) printf("- ");			// if mnist_value is 0, print a small char like ' ' or '-'
	else printf("8 ");							// if mnist_value is non-zero, paint the pixel using '8'
	if (count % 28 == 0) printf("\n");			// if col_count = 28, start a new line
}

// Memory Management-------------------------------------------------------------------------------------------

/*
* Memory management tool, creates 2D arrays 
* input: two ints, row size and collum size
* output: list of pointers to the arrays with the enterd size
*/ // Note: mnist_train.csv will be ignored, it's too big
int** make_2D_int_vectors(int rows, int cols){
	int* data = calloc(rows * cols, sizeof(int));
	int** row_ptr = malloc(rows * sizeof(int*));
	if(!data || !row_ptr){
		free(data);
		free(row_ptr);
		return NULL;
	}
	for(int i = 0; i < rows; i++){
		row_ptr[i] = data + i * cols;
	}
	return row_ptr;
}

/*
* frees up space from a multi dimensional array
* input: multi-dimensional array of integers
* output: nothing
*/
void destroyArray(int** arr){
	if(!arr) return;
	free(*arr); // frees basis arrays
	free(arr); // frees basis_vectors array
}
