
from src.behaviour import classify_behaviour


# TEST 1: Normal Posture
normal_keypoints = {
    "nose": (320, 100, 0.95),
    "left_shoulder": (280, 160, 0.95),
    "right_shoulder": (360, 160, 0.95)
}


# TEST 2: Looking Sideways
sideways_keypoints = {
    "nose": (355, 100, 0.95),
    "left_shoulder": (280, 160, 0.95),
    "right_shoulder": (360, 160, 0.95)
}


# TEST 3: Looking Down
down_keypoints = {
    "nose": (320, 190, 0.95),
    "left_shoulder": (280, 160, 0.95),
    "right_shoulder": (360, 160, 0.95)
}


# Run all tests
print("\n--- POSTURE TESTING ---")

print("\nTest 1: Normal")
print(classify_behaviour(normal_keypoints, 1))

print("\nTest 2: Looking Sideways")
print(classify_behaviour(sideways_keypoints, 2))

print("\nTest 3: Looking Down")
print(classify_behaviour(down_keypoints, 3))

# TEST 4: Unknown Posture

unknown_keypoints = {
    "nose": (320, 100, 0.10),
    "left_shoulder": (280, 160, 0.95),
    "right_shoulder": (360, 160, 0.95)
}

print("\nTest 4: Unknown")
print(classify_behaviour(unknown_keypoints, 4))