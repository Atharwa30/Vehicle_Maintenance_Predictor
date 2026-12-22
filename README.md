# Vehicle Maintenance Predictor

This Streamlit app estimates whether a vehicle needs maintenance using its service history, usage, and sensor readings. It shows a maintenance recommendation and the model’s estimated probability that service is needed.

## Run locally

With Git and Python 3.11 installed, run these commands in PowerShell.

```powershell
git clone https://github.com/Atharwa30/Vehicle_Maintenance_Predictor.git
cd Vehicle_Maintenance_Predictor
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Enter the vehicle details, including mileage in kilometres, days since the last service, brake wear percentage, and tire pressure in PSI. Select **Predict Maintenance** to see the result.

Use the prediction as a guide. Follow the manufacturer's service schedule and consult a mechanic for safety concerns.

## How it works

On startup, `app.py` reads `vehicle_maintenance_dataset (1).csv`, removes duplicate rows, and excludes `Vehicle_ID` from the inputs. A scikit-learn pipeline encodes categorical features and trains a random forest classifier to predict `Maintenance_Required`.

Keep the CSV beside `app.py` with its original filename. The app trains from the CSV, so you can leave `vehicle_maintenance_model.zip` compressed.

## Contributors

<table>
  <tr>
    <td align="center" width="33%"><a href="https://github.com/Atharwa30"><img src="https://github.com/Atharwa30.png?size=160" width="80" height="80" alt="Atharwa Chandrashekhar Sadawarte"><br><strong>Atharwa Chandrashekhar Sadawarte</strong><br>@Atharwa30</a></td>
    <td align="center" width="33%"><a href="https://github.com/V-181"><img src="https://github.com/V-181.png?size=160" width="80" height="80" alt="Vikas Prabhakaran"><br><strong>Vikas Prabhakaran</strong><br>@V-181</a></td>
    <td align="center" width="33%"><a href="https://github.com/divyanshupurbia478-sudo"><img src="https://github.com/divyanshupurbia478-sudo.png?size=160" width="80" height="80" alt="Divyanshu Purbia"><br><strong>Divyanshu Purbia</strong><br>@divyanshupurbia478-sudo</a></td>
  </tr>
</table>
