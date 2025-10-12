





# Task 1
# Values are dictionaries containing: name, scores, attendance
students = {
    "S001": {"name": "Gega Tvaradze", "scores": [85, 90, 78, 92], "attendance": 28},
    "S002": {"name": "Davit Karoiani", "scores": [72, 81, 77, 80], "attendance": 25},
    "S003": {"name": "Mamuka Lomjaria", "scores": [94, 89, 91, 88], "attendance": 30},
    "S004": {"name": "Nini Mikadze", "scores": [65, 70, 68, 72], "attendance": 22},
    "S005": {"name": "Ani Chumburidze", "scores": [88, 84, 90, 86], "attendance": 27},
    "S006": {"name": "Misho Dumbadze", "scores": [91, 93, 89, 95], "attendance": 15},
    "S007": {"name": "Elene Margalitadze", "scores": [78, 82, 80, 79], "attendance": 26},
    "S008": {"name": "Nino Amiranashvili", "scores": [99, 97, 96, 98], "attendance": 30},
    "S009": {"name": "Giorgi Ksovreli", "scores": [60, 64, 58, 62], "attendance": 5},
    "S010": {"name": "Sergi Arabidze", "scores": [83, 86, 85, 87], "attendance": 12}
}


def calculate_average(scores: list) -> float:
    """ Returns the average of a list of scores, rounded to 2 decimals """
    return sum(scores) / len(scores)


def assign_grade(average: float) -> str:
    """Returns letter grade based on average:  A: 90-100, B: 80-89, C: 70-79, D: 60-69, F: 0-59"""
    if average >= 90:
        return "A"
    elif average >= 80:
        return "B"
    elif average >= 70:
        return "C"
    elif average >= 60:
        return "D"
    elif average >= 0:
        return "F"
    else:
        return "Invalid average grade"  # only for impossible negatives


def check_eligibility(student_dict: dict, total_classes: int) -> tuple:
    """ Returns a tuple: (passed: bool, reason: str)
        Student passes if: average ≥ 60 AND attendance ≥ 75%
        Reason explains pass/fail status
    """

    passed = "they have average >= 60 and attendance >= 75%"
    didnt_pass = "they don't have average >= 60 or attendance >= 75%"

    student_grade = calculate_average(student_dict["scores"])
    student_attendance = 100 * student_dict["attendance"] / total_classes
    if student_attendance >= 75.00 and student_grade >= 60.00:
        return True, "They passed, because " + passed
    else:
        return False, "They didn't pass, because " + didnt_pass


def find_top_performers(students: dict, n: int) -> list:
    """
    Returns list of top n student IDs by average score
    Format: [(”S001”, 95.5), (”S003”, 92.3), ...]
    """
    lst = []
    for student_id, info in students.items():
        lst.append((student_id, calculate_average(info["scores"])))

    return sorted(lst, key=lambda x: x[1], reverse=True)[:n]


def  generate_report(students: dict) -> dict:
    """ Returns dictionary with course statistics:
        total_students, passed_count, failed_count
        class_average, highest_score, lowest_score
        average_attendance_rate
    """
    # total students
    total_students = len(students)
    passed_count = 0
    failed_count = 0

    # computing passed_count and failed_count
    for student in students.values():
        if check_eligibility(student, 30)[0]:
            passed_count += 1
        else:
            failed_count += 1

    # computing class_average
    sum_of_average_scores = 0
    for student in students.values():
        sum_of_average_scores += calculate_average(student["scores"])

    class_average = sum_of_average_scores / total_students

    perfomers = find_top_performers(students, total_students)

    # fetching highest and lowest scores
    highest_score = perfomers[0][1]
    lowest_score = perfomers[-1][1]

    # computing attendance rate
    average_attendance_rate = 0

    for student in students.values():
        average_attendance_rate += student["attendance"]

    average_attendance_rate /= (total_students * 30)
    average_attendance_rate = round(average_attendance_rate * 100, 2)

    return {"total_students": total_students,
            "passed_count": passed_count,
            "failed_count": failed_count,
            "class_average": class_average,
            "highest_score": highest_score,
            "lowest_score": lowest_score,
            "average_attendance_rate": average_attendance_rate}


print("\n=== COURSE STATISTICS ===")
generated_report = generate_report(students)
for key, value in generated_report.items():
    print(f"{key}: {value}")


print("\n=== TOP 5 PERFORMERS ===")
for student in find_top_performers(students, 5):
    print(student[0] + " - " + students[student[0]]["name"] + ": "
          + str(student[1]) + " (" + assign_grade(student[1]) + ")")


print("=== STUDENTS WHO FAILED ===")
for id, student in students.items():
    value = check_eligibility(student, 30)
    if not value[0]:
        print(f"{id} - {value[1]} " + " (" + str(calculate_average(student["scores"])) + ")")

print("\n=== GRADE DISTRIBUTION ===")
dictionary = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0, "F": 0}
for student in students.values():
    dictionary[assign_grade(calculate_average(student["scores"]))] += 1

for key, value in dictionary.items():
    print(f"{key}: " + str(value) + " students")