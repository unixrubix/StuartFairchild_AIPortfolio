# Stuart Fairchild - AI Portfolio

A portfolio of work from my AI learning journey. The highlights:

## ITAI 2374 - Robotics Operating System

This course focused on gaining the fundamentals for using the Robotics Operating System by using the Sunfounder PiDog V2 Robot kit. The PiDog is a quadruped dog-like robot similar to the Boston Dynamic's Spot. The PiDog operates on a Raspberry Pi 5 platform with a Robot HAT to handle the servo and sensor integration.

The PiDog gives a unique study on movement and sensing environment with the quadruped design. The platform also includes capability for integration with LLM platforms and enough onboard power to run a local Ollama model. All of which we covered in this course.

The culmination of the course is found in the example provided - our final project focused on an autonomous peer detection and pathfinding solution that would have 2 of the PiDogs autonomously move through a room to find their peer and bark when the peer is detected.

## ITAI 1371 - Machine Learning

My final project for this course culminates the course's totality. I used a Kaggle dataset "HR Analytics: Job Change of Data Scientists" with the goal of predicting the likelihood of a candidate from a company's training course to look for a new job with the company after training is complete.

The highlights of the project were:

Performing Exploratory Data Analysis on the dataset, identifying important features and engineering features to train the model.

Exploration and application of various classification algorithyms to train the model, discussing the strengths and weaknesses of each.

Key takeaways:

The model's output reached an accuracy of 0.79 with an ROC AUC of 0.78; however, it's accuracy, precision, and F1 scores were near 0.55, which shows the model has weak performance in predictions.

Inference on improving outcome: Metrics from course completion or performance along with the supplied demographic data could produce a better prediction.

## ITAI 1378 - Computer Vision

This course's capstone project consisted of designing and building a detection and classification pipeline for bird species at my backyard feeder.

The project used the Pytorch framework and the YOLO11Large model with a custom trained classifier model in a secondary pipeline step.

The final performance of the detection pipeline worked well, with birds generally detected correctly and classified according to the 7 bird species the model was trained on.

To explore the project further:

https://github.com/unixrubix/ITAI1378-capstone-group8

## Personal Projects

To highlight a personal project I've worked on -

Drawings Label Extract: Uses PDF parsing, OCR, and OpenCV to find and extract labels from CAD drawings for printing to device labels with a further planned step of capturing the device serial numbers and MAC addresses for records.
