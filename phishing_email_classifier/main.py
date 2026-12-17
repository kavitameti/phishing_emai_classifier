print("Welcome to Phishing Email Classifier")

email = input("Enter email message: ")

if "urgent" in email.lower() or "password" in email.lower():
    print("Warning: This email may be phishing!")
else:
    print("This email looks safe.")
