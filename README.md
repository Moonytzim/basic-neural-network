# A Basic Neural Network (Using only Numpy library)
## **Description**: An OCR model for 28x28px single-digit images (Using only Numpy library).
**network_general.py**: where our model gets trained and tested, the model is being stored for manual use in the same folder as "weights.npz". <br>
**manual_check.py**: where we can let the model guess the digits we wrote ourselves. <br>
**weights.npz**: where our weights and biases sets of values are being stored, they represent the "trained model", we use the .npz file in **manual_check.py**. <br>
**MNIST_dataset**: this folder has 4 files, 2 for training the model, and 2 for testing the model, each 2 have the images themselves, and their labels. This folder is being used for training the model. <br>
**images**: containing 3 folders, each folder has a set of 10 digits I wrote, used in **manual_check.py** <br>
## **The process of building the project**:
Neural Networks is a topic I wanted to learn a long time, this project uses advanced Math, as you learn in courses like Calculus 2 or Linear Algebra, fortunately I have a slight background in those topics, but I did learn new things such as gradients, multi-variable functions, partial derivatives and more. <br>
Simply, the process of training the model is when the program loops through images, and tweaks certain weights/biases values in order to minimize the Loss function. <br>
Minimized loss means a more correct and certain predictions. <br>
The loss function can be imagined as nice a view full of mountains and valleys, where our job is to go in the direction of the steepest descent, where the loss is the lowest, and the step size is our "learning_rate" variable.

I made an organized pdf file (I am very proud of it), the pdf is in the project folder, use for visualising the system and for calculating all derivatives.

## **Explaining the code**:
(Before running just make sure folder paths are correct) <br>
Firstly, weights and biases are initialized randomally, the constant NEURONS can be changed, the higher it is the more precise the model, but the longer it'll take to train. <br>
Secondly, we're running through the images (and training the model), in the back propagation process, we're calculating the gradients which are vectors indicating the steepest ascent, so we're assigning w<sub>0</sub>, b<sub>0</sub>, b<sub>1</sub> and w<sub>1</sub> to go in the negative (opposite) direction of their gradient, making them generate less loss. <br>
Then we test to make sure we got a nice and precise model, and finally saving the model weights and biases for later use.



## **Acknowledgements**

**Dr. Aviv Censor** - Mathematics lecturer at the Technion, whose calculus and linear algebra playlists were an absolute delight to learn from. <br>

**Dr. Raj Abhijit Dandekar** - Whose YouTube lecture series on building Neural Networks from scratch was an invaluable guide throughout this project.
[Neural Networks Playlist](https://www.youtube.com/playlist?list=PLPTV0NXA_ZSj6tNyn_UadmUeU3Q3oR-hu) <br>

**Claude AI (Anthropic) & Gemini (Google)** - AI assistants that helped debug, explain, and refine ideas during development. <br>
