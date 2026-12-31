
import math

# Threshold values
CONFIDENCE_THRESHOLD = 0.30
SIDEWAYS_THRESHOLD = 0.30
DOWN_THRESHOLD = 0.25


def classify_behaviour(keypoints, student_id):

    # Required body points
    required = ["nose", "left_shoulder", "right_shoulder"]

    # Check missing keypoints
    for point in required:

        if point not in keypoints:
            return {
                "student_id": student_id,
                "behaviour": "Unknown"
            }

        if keypoints[point][2] < CONFIDENCE_THRESHOLD:
            return {
                "student_id": student_id,
                "behaviour": "Unknown"
            }

    # Get coordinates
    nose = keypoints["nose"]

    left = keypoints["left_shoulder"]

    right = keypoints["right_shoulder"]

    # Calculate shoulder center
    center_x = (left[0] + right[0]) / 2
    center_y = (left[1] + right[1]) / 2

    # Calculate shoulder width
    shoulder_width = math.dist(
        (left[0], left[1]),
        (right[0], right[1])
    )

    if shoulder_width < 1:
        return {
            "student_id": student_id,
            "behaviour": "Unknown"
        }

    # Calculate ratios
    horizontal_ratio = abs(
        nose[0] - center_x
    ) / shoulder_width

    vertical_ratio = (
        nose[1] - center_y
    ) / shoulder_width

    # Behaviour classification
    if horizontal_ratio > SIDEWAYS_THRESHOLD:

        behaviour = "Looking Sideways"

    elif vertical_ratio > DOWN_THRESHOLD:

        behaviour = "Looking Down"

    else:

        behaviour = "Normal"

    return {
        "student_id": student_id,
        "behaviour": behaviour
    }


# Testing
if __name__ == "__main__":

    keypoints = {
        "nose": (320, 100, 0.95),
        "left_shoulder": (280, 160, 0.95),
        "right_shoulder": (360, 160, 0.95)
    }

    result = classify_behaviour(keypoints, 1)

    print("Behaviour Analysis Result:")
    print(result)
