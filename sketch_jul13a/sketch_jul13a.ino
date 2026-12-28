#include <Servo.h>

// Create 3 separate servo objects
Servo greenServo;
Servo blueServo;
Servo redServo;

void setup() {
  // Start listening to the Python script at 9600 baud
  Serial.begin(9600);
  
  // Attach the 3 servos to Pins 9, 10, and 11
  greenServo.attach(9);
  blueServo.attach(10);
  redServo.attach(11);
  
  // Make sure all lids start CLOSED (hardware.py says CLOSE_ANGLE = 90)
  greenServo.write(90);
  blueServo.write(90);
  redServo.write(90);
}

void loop() {
  // Listen for a command from Python (e.g. "GREEN 0" or "RED 90")
  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    command.trim(); 
    
    // Find the space between the word and the number
    int spaceIndex = command.indexOf(' ');
    
    if (spaceIndex > 0) {
      // Split the command into the bin name and the angle
      String bin = command.substring(0, spaceIndex);
      int angle = command.substring(spaceIndex + 1).toInt();
      
      // Move the correct servo!
      if (bin == "GREEN") {
        greenServo.write(angle);
      } 
      else if (bin == "BLUE") {
        blueServo.write(angle);
      } 
      else if (bin == "RED") {
        redServo.write(angle);
      }
    }
  }
}