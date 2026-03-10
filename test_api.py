import requests

url = 'http://127.0.0.1:5001/api/upload'
files = {'video': open(r'c:\Users\dell\Downloads\Phone Link\dataset\fake\fake.mp4', 'rb')}

response = requests.post(url, files=files)
print("Status Code:", response.status_code)
print("Result:", response.json())
