import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import threading


class CarSearchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("CarInfo AI - Intelligent Search System")
        self.root.geometry("1100x700")


        self.df = None
        self.model = None
        self.embeddings = None


        header_frame = tk.Frame(root, bg="#f0f0f0", pady=10)
        header_frame.pack(fill="x")

        title_label = tk.Label(header_frame, text="CarInfo AI", font=("Arial", 24, "bold"), bg="#f0f0f0", fg="#333")
        title_label.pack()
        subtitle_label = tk.Label(header_frame, text="Search cars using natural language descriptions",
                                  font=("Arial", 12), bg="#f0f0f0", fg="#666")
        subtitle_label.pack()


        search_frame = tk.Frame(root, pady=10)
        search_frame.pack(fill="x", padx=20)

        tk.Label(search_frame, text="Enter your query (e.g., 'SUV under 2 million with diesel engine'):",
                 font=("Arial", 10, "bold")).pack(anchor="w")

        self.search_entry = tk.Entry(search_frame, font=("Arial", 12))
        self.search_entry.pack(fill="x", pady=5)
        self.search_entry.bind('<Return>', lambda event: self.perform_search())  # Press Enter to search

        self.search_button = tk.Button(search_frame, text="Search", font=("Arial", 11, "bold"),
                                       bg="#4CAF50", fg="white", command=self.perform_search, state="disabled")
        self.search_button.pack(pady=5)


        self.status_label = tk.Label(search_frame, text="System Status: Initializing...", fg="red",
                                     font=("Arial", 9, "italic"))
        self.status_label.pack()


        results_frame = tk.Frame(root)
        results_frame.pack(fill="both", expand=True, padx=20, pady=10)


        columns = ("Brand", "Model", "Year", "Price", "Power", "Mileage", "Fuel_Type", "Relevance")
        self.tree = ttk.Treeview(results_frame, columns=columns, show="headings")


        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=100, anchor="center")


        self.tree.column("Brand", width=120)
        self.tree.column("Model", width=120)
        self.tree.column("Price", width=100)
        self.tree.column("Relevance", width=80)


        scrollbar = ttk.Scrollbar(results_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)

        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")


        threading.Thread(target=self.load_data, daemon=True).start()

    def load_data(self):

        try:
            self.update_status("Loading 'car.csv' dataset...", "orange")


            self.df = pd.read_csv("car.csv")


            self.update_status("Processing text descriptions...", "orange")

            def create_desc(row):

                return (f"Brand: {row['Brand']}, Model: {row['Model']}, Year: {row['Year']}, "
                        f"Engine: {row['Engine']} CC, Power: {row['Power']} BHP, "
                        f"Transmission: {row['Transmission']}, Fuel: {row['Fuel_Type']}, "
                        f"Mileage: {row['Mileage']}, Driven: {row['Kilometers_Driven']} km, "
                        f"Price: {row['Price']}")

            self.df['full_description'] = self.df.apply(create_desc, axis=1)


            self.update_status("Loading AI Model (this may take a moment)...", "blue")
            self.model = SentenceTransformer('all-MiniLM-L6-v2')


            self.update_status("Vectorizing data...", "blue")
            self.embeddings = self.model.encode(self.df['full_description'].tolist(), show_progress_bar=False)


            self.update_status(f"Ready! Loaded {len(self.df)} cars.", "green")
            self.root.after(0, lambda: self.search_button.config(state="normal"))

        except FileNotFoundError:
            self.update_status("Error: 'car.csv' not found!", "red")
            messagebox.showerror("Error", "File 'car.csv' was not found in the project folder.")
        except Exception as e:
            self.update_status(f"Error: {str(e)}", "red")
            print(e)

    def update_status(self, text, color):

        self.root.after(0, lambda: self.status_label.config(text=text, fg=color))

    def perform_search(self):
        query = self.search_entry.get()
        if not query:
            messagebox.showwarning("Warning", "Please enter a search query.")
            return

        if self.model is None or self.embeddings is None:
            messagebox.showerror("Error", "System is still loading. Please wait.")
            return

        self.update_status("Searching...", "blue")

        try:

            query_embedding = self.model.encode([query])


            similarities = cosine_similarity(query_embedding, self.embeddings)[0]


            results_df = self.df.copy()
            results_df['relevance'] = similarities


            top_results = results_df.sort_values(by='relevance', ascending=False).head(50)


            query_lower = query.lower()


            if any(word in query_lower for word in ['powerful', 'fast', 'sport', 'high hp', 'strong']):

                top_results = top_results.sort_values(by='Power', ascending=False)


            elif any(word in query_lower for word in ['cheap', 'budget', 'affordable', 'low price']):

                top_results = top_results.sort_values(by='Price', ascending=True)


            elif any(word in query_lower for word in ['expensive', 'luxury', 'premium']):
                top_results = top_results.sort_values(by='Price', ascending=False)


            elif any(word in query_lower for word in ['new', 'latest', 'modern']):
                top_results = top_results.sort_values(by='Year', ascending=False)


            final_results = top_results.head(15)


            for item in self.tree.get_children():
                self.tree.delete(item)

            for index, row in final_results.iterrows():
                self.tree.insert("", "end", values=(
                    row['Brand'],
                    row['Model'],
                    row['Year'],
                    f"{row['Price']:,}",
                    row['Power'],
                    row['Mileage'],
                    row['Fuel_Type'],
                    f"{row['relevance']:.2%}"
                ))

            self.update_status(f"Found top results for: '{query}'", "green")

        except Exception as e:
            self.update_status("Search Error", "red")
            messagebox.showerror("Search Error", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    app = CarSearchApp(root)
    root.mainloop()