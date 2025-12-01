import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from fpdf import FPDF
import matplotlib.pyplot as plt

class BigMartApp:
    def __init__(self, root):
        self.root = root
        self.root.title("BigMart Sales Prediction System")
        self.root.geometry("1050x700")
        self.root.configure(bg="#e8f0fe")

        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.style.configure("TButton", font=("Segoe UI", 12), padding=10)
        self.style.configure("TLabel", font=("Segoe UI", 14), background="#e8f0fe", foreground="#333")

        ttk.Label(root, text="BigMart Sales Prediction System", font=("Segoe UI", 20, "bold")).pack(pady=10)

        self.status_label = ttk.Label(root, text="Load a CSV file to begin.")
        self.status_label.pack(pady=5)

        self.btn_frame = ttk.Frame(root)
        self.btn_frame.pack(pady=10)

        buttons = [
            ("Load CSV Data", self.load_csv_data, "#4caf50"),
            ("Predict & Save to CSV", self.predict_and_save, "#2196f3"),
            ("View Predictions", self.view_predictions, "#009688"),
            ("Generate PDF Report", self.generate_pdf_report, "#9c27b0"),
            ("Export to Excel", self.export_to_excel, "#3f51b5"),
            ("Show Charts", self.show_charts, "#ff9800"),
            ("Real-time Prediction", self.realtime_prediction, "#795548"),
            ("Feature Importance", self.show_feature_importance, "#607d8b"),
            ("Exit", root.quit, "#f44336")
        ]

        for i, (text, cmd, color) in enumerate(buttons):
            btn = tk.Button(self.btn_frame, text=text, command=cmd, font=("Segoe UI", 11),
                            width=25, bg=color, fg="white", bd=0, activebackground=color)
            btn.grid(row=i // 2, column=i % 2, padx=10, pady=8)
    def load_csv_data(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        try:
            self.data = pd.read_csv(file_path)

            self.data['Item_Weight'] = self.data['Item_Weight'].fillna(self.data['Item_Weight'].mean())
            self.data['Outlet_Size'] = self.data['Outlet_Size'].fillna(self.data['Outlet_Size'].mode()[0])
            self.data['Item_Fat_Content'] = self.data['Item_Fat_Content'].replace(
                {'low fat': 'Low Fat', 'LF': 'Low Fat', 'reg': 'Regular'}
            )

            self.le_dict = {}
            for col in ['Item_Fat_Content', 'Outlet_Identifier', 'Outlet_Size',
                        'Outlet_Location_Type', 'Outlet_Type', 'Item_Type']:
                le = LabelEncoder()
                self.data[col] = le.fit_transform(self.data[col])
                self.le_dict[col] = le

            self.features = ['Item_Weight', 'Item_Fat_Content', 'Item_Visibility', 'Item_Type',
                             'Item_MRP', 'Outlet_Identifier', 'Outlet_Establishment_Year',
                             'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type']

            self.X = self.data[self.features]
            if 'Item_Outlet_Sales' in self.data.columns:
                self.y = self.data['Item_Outlet_Sales']
                self.actual_available = True
            else:
                self.y = np.random.rand(len(self.X)) * 5000
                self.actual_available = False

            self.model = RandomForestRegressor(n_estimators=100, random_state=42)
            self.model.fit(self.X, self.y)

            self.status_label.config(text="CSV Loaded and Model Trained Successfully.")
            messagebox.showinfo("Success", "CSV loaded and model trained!")
        except Exception as e:
            self.status_label.config(text="Failed to load/process CSV.")
            messagebox.showerror("Error", f"Failed to load/process CSV:\n{e}")

    def predict_and_save(self):
        try:
            predictions = self.model.predict(self.X)
            self.data['Predicted_Sales'] = predictions
            self.data.to_csv("predicted_sales.csv", index=False)
            self.status_label.config(text="Predictions saved to predicted_sales.csv")
            messagebox.showinfo("Success", "Predictions saved to predicted_sales.csv")
        except Exception as e:
            messagebox.showerror("Error", f"Prediction error:\n{e}")
    def view_predictions(self):
        try:
            df = pd.read_csv("predicted_sales.csv")
            top = tk.Toplevel(self.root)
            top.title("Predicted Sales")
            top.geometry("1000x400")

            search_frame = tk.Frame(top)
            search_frame.pack(pady=5)
            tk.Label(search_frame, text="Search Item ID:").pack(side=tk.LEFT)
            search_entry = tk.Entry(search_frame)
            search_entry.pack(side=tk.LEFT)

            def search():
                query = search_entry.get().strip()
                filtered = df[df['Item_Identifier'].astype(str).str.contains(query)]
                self.populate_tree(tree, filtered)

            tk.Button(search_frame, text="Search", command=search).pack(side=tk.LEFT)

            tree = ttk.Treeview(top, columns=list(df.columns), show='headings')
            tree.pack(expand=True, fill='both')

            for col in df.columns:
                tree.heading(col, text=col)
                tree.column(col, anchor='center')

            self.populate_tree(tree, df)
        except Exception as e:
            messagebox.showerror("Error", f"View error:\n{e}")

    def populate_tree(self, tree, df):
        for row in tree.get_children():
            tree.delete(row)
        for _, row in df.iterrows():
            values = list(row)
            tag = ''
            if row['Predicted_Sales'] >= 4000:
                tag = 'high'
            elif row['Predicted_Sales'] >= 2000:
                tag = 'medium'
            else:
                tag = 'low'
            tree.insert("", "end", values=values, tags=(tag,))
        tree.tag_configure('high', background='#c8e6c9')
        tree.tag_configure('medium', background='#fff9c4')
        tree.tag_configure('low', background='#ffcdd2')

    def generate_pdf_report(self):
        try:
            df = pd.read_csv("predicted_sales.csv")
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", "B", 16)
            pdf.cell(0, 10, "BigMart Prediction Report", ln=True, align="C")

            pdf.set_font("Arial", "B", 12)
            pdf.cell(60, 10, "Item ID", 1)
            pdf.cell(60, 10, "Outlet ID", 1)
            pdf.cell(60, 10, "Predicted Sales", 1, ln=True)

            pdf.set_font("Arial", "", 12)
            for _, row in df.iterrows():
                pdf.cell(60, 10, str(row.get('Item_Identifier', 'N/A')), 1)
                pdf.cell(60, 10, str(row.get('Outlet_Identifier', 'N/A')), 1)
                pdf.cell(60, 10, f"{row['Predicted_Sales']:.2f}", 1, ln=True)

            pdf.output("BigMart_Prediction_Report.pdf")
            messagebox.showinfo("Success", "PDF saved as BigMart_Prediction_Report.pdf")
        except Exception as e:
            messagebox.showerror("Error", f"PDF error:\n{e}")
    def export_to_excel(self):
        try:
            df = pd.read_csv("predicted_sales.csv")
            df.to_excel("BigMart_Predictions.xlsx", index=False)
            messagebox.showinfo("Success", "Excel file saved: BigMart_Predictions.xlsx")
        except Exception as e:
            messagebox.showerror("Error", f"Excel export error:\n{e}")

    def show_charts(self):
        try:
            df = pd.read_csv("predicted_sales.csv")
            top_items = df.sort_values(by='Predicted_Sales', ascending=False).head(10)
            plt.figure(figsize=(10, 6))
            plt.bar(top_items['Item_Identifier'], top_items['Predicted_Sales'])
            plt.title("Top 10 Predicted Sales")
            plt.xlabel("Item Identifier")
            plt.ylabel("Predicted Sales")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig("top10_chart.png")
            plt.show()
        except Exception as e:
            messagebox.showerror("Error", f"Chart error:\n{e}")

    def show_feature_importance(self):
        try:
            importance = self.model.feature_importances_
            plt.figure(figsize=(10, 5))
            plt.bar(self.features, importance)
            plt.title("Feature Importance")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
        except Exception as e:
            messagebox.showerror("Error", f"Feature importance error:\n{e}")
    def realtime_prediction(self):
        try:
            if not hasattr(self, 'model') or not hasattr(self, 'le_dict'):
                messagebox.showerror("Error", "Please load CSV and train the model first.")
                return

            win = tk.Toplevel(self.root)
            win.title("Real-time Prediction")
            win.geometry("450x700")

            tk.Label(win, text="Enter Feature Values", font=("Segoe UI", 14, "bold")).pack(pady=10)
            entries = {}

            categorical_features = ['Item_Fat_Content', 'Outlet_Identifier', 'Outlet_Size',
                                    'Outlet_Location_Type', 'Outlet_Type', 'Item_Type']

            for feature in self.features:
                tk.Label(win, text=feature).pack()

                if feature in categorical_features:
                    values = list(self.le_dict[feature].classes_)
                    combo = ttk.Combobox(win, values=values, state="readonly")
                    combo.pack()
                    combo.current(0)
                    entries[feature] = combo
                else:
                    entry = tk.Entry(win)
                    entry.pack()
                    entries[feature] = entry

            def show_help():
                help_win = tk.Toplevel(win)
                help_win.title("Encoding Help")
                help_text = tk.Text(help_win, wrap="word", font=("Segoe UI", 11))
                help_text.pack(expand=True, fill="both")
                for col, le in self.le_dict.items():
                    help_text.insert("end", f"{col}:\n")
                    for i, val in enumerate(le.classes_):
                        help_text.insert("end", f"  {i} = {val}\n")
                    help_text.insert("end", "\n")

            def predict_now():
                try:
                    values = []
                    for feat in self.features:
                        val = entries[feat].get()
                        if val.strip() == "":
                            raise ValueError(f"Please provide a value for '{feat}'.")

                        if feat in categorical_features:
                            if val not in self.le_dict[feat].classes_:
                                raise ValueError(f"Invalid value '{val}' for feature '{feat}'")
                            val = self.le_dict[feat].transform([val])[0]
                        else:
                            val = float(val)

                        values.append(val)

                    input_data = np.array([values])
                    result = self.model.predict(input_data)[0]
                    messagebox.showinfo("Predicted Sales", f"Predicted Sales: ₹{result:.2f}")
                except Exception as e:
                    messagebox.showerror("Input Error", f"Error in prediction:\n{e}")

            ttk.Button(win, text="Predict", command=predict_now).pack(pady=10)
            ttk.Button(win, text="Show Encoding Help", command=show_help).pack(pady=5)

        except Exception as e:
            messagebox.showerror("Error", f"Real-time prediction error:\n{e}")
if __name__ == "__main__":
    root = tk.Tk()
    app = BigMartApp(root)
    root.mainloop()
